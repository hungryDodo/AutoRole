from datetime import datetime, timedelta

import numpy as np
import pytest

from autorole.data.epa_aqs_pm25_task_reporting import evaluate_flag_reporting, reporting_replay


def replay(states, policy, *, data=None, ack=None, beacon=None):
    empty = np.zeros(states.shape, dtype=bool)
    return reporting_replay(states, budget=4, policy='positive_heartbeat',
        data_erased=empty if data is None else data, ack_erased=empty if ack is None else ack,
        rendezvous=policy, beacon_erased=empty if beacon is None else beacon)


def test_fixed_and_paid_control_slot_accounting():
    states = np.ones((6, 8), dtype=np.uint8)
    dense, paid = replay(states, 'fixed_dense'), replay(states, 'paid_watch')
    d, p = dense['rendezvous'], paid['rendezvous']
    assert d['awake_hours'] == [True] * 6
    assert p['awake_hours'] == [True, True, True, False, False, False]
    assert p['control_hours'] == [True, False, False, False, False, False]
    assert p['cost']['beacon_tx_attempts'] == 1 and p['cost']['beacon_tx_bytes'] == 13
    assert sum(paid['send_masks'][0]) <= 3 and sum(dense['send_masks'][0]) <= 4
    assert p['cost']['cca_attempts'] == 0 and p['cost']['active_wait_subslots'] == 0
    cost = p['cost']
    assert (cost['radio_tx_subslots'], cost['radio_rx_subslots']) == (17, 31)
    assert (cost['radio_wake_events'], cost['radio_sleep_events'], cost['radio_tx_rx_switches']) == (19, 19, 23)
    assert (cost['beacon_tx_payload_bytes'], cost['beacon_tx_header_bytes']) == (5, 8)
    assert (cost['beacon_rx_payload_bytes'], cost['beacon_rx_header_bytes']) == (40, 64)
    assert (cost['beacon_decode_attempts'], cost['receiver_plan_updates']) == (8, 1)
    assert (cost['source_beacon_decisions'], cost['source_slot_decisions']) == (8, 24)


def test_beacon_loss_fallback_and_stale_plan_discard():
    states = np.full((18, 8), 2, dtype=np.uint8)
    beacon = np.zeros(states.shape, dtype=bool)
    beacon[6, 0] = True
    result = replay(states, 'paid_watch', beacon=beacon)
    rv = result['rendezvous']
    assert rv['plan_masks'][0] == 7 and rv['plan_masks'][6] == 63
    assert rv['beacon_listen_masks'][6] & 1
    assert not rv['beacon_decode_masks'][6] & 1
    assert rv['known_plan_masks'][6][0] == 7
    assert rv['known_plan_masks'][12][0] == 63


def test_dense_knowledge_discarded_and_expiry_precedes_plan():
    states = np.ones((13, 8), dtype=np.uint8)
    states[1:7, 4] = 2
    states[6, 0] = 2
    rv = replay(states, 'paid_watch')['rendezvous']
    assert rv['plan_masks'][6] == 63 and rv['known_plan_masks'][6][0] == 63
    assert rv['plan_masks'][12] == 7 and rv['known_plan_masks'][12][0] == 7
    assert not rv['beacon_listen_masks'][12] & 1

    states[:] = 2
    data = np.zeros(states.shape, dtype=bool)
    data[7:] = True
    result = replay(states, 'paid_watch', data=data)
    assert result['rendezvous']['plan_masks'][6] == 63
    assert result['rendezvous']['plan_masks'][12] == 7


def test_known_plan_is_always_subset_of_actual_plan_under_beacon_loss():
    states = np.full((18, 8), 2, dtype=np.uint8)
    beacon = np.zeros(states.shape, dtype=bool)
    beacon[6, ::2] = True
    beacon[12, 1::2] = True
    rv = replay(states, 'paid_watch', beacon=beacon)['rendezvous']
    assert all(not (known & ~actual) for actual, row in zip(rv['plan_masks'], rv['known_plan_masks']) for known in row)


def test_deferred_is_not_failed_data_and_pending_retries_current_state():
    states = np.ones((18, 8), dtype=np.uint8)
    states[3:6, 4] = 2
    states[6:, 4] = 1
    result = replay(states, 'fixed_sparse3')
    assert result['rendezvous']['cost']['deferred_opportunities'] > 0
    assert result['cost']['data_losses'] == 0 and result['cost']['ack_timeouts'] == 0
    states[:] = 2
    ack = np.zeros(states.shape, dtype=bool)
    ack[1, 4] = True
    states[2:, 4] = 1
    lost = replay(states, 'fixed_dense', ack=ack)
    assert lost['ack_masks'][1][4] is False
    assert any(row[4] for row in lost['send_masks'][2:])


def test_radio_masks_recount_and_no_overlap():
    states = np.full((12, 8), 2, dtype=np.uint8)
    result = replay(states, 'paid_watch')
    rv, sink = result['rendezvous'], 1 << 8
    tx, rx = rv['radio_tx_masks'], rv['radio_rx_masks']
    assert len(tx) == len(rx) == 12 and all(len(row) == 8 for row in tx + rx)
    assert all(not (a & b) for txrow, rxrow in zip(tx, rx) for a, b in zip(txrow, rxrow))
    assert tx[0][0] & sink and rx[0][1] & sink
    assert rv['cost']['radio_tx_subslots'] == sum(int(mask).bit_count() for row in tx for mask in row)
    assert rv['cost']['radio_rx_subslots'] == sum(int(mask).bit_count() for row in rx for mask in row)
    assert rv['cost']['radio_wake_events'] > 0 and rv['cost']['radio_sleep_events'] > 0


def test_prefix_and_nonowner_beacon_decisions_are_local():
    states = np.ones((18, 8), dtype=np.uint8)
    base = replay(states, 'paid_watch')
    future = states.copy()
    future[9:] = 2
    changed = replay(future, 'paid_watch')
    for key in ('send_masks', 'delivered_masks', 'ack_masks', 'cache_states', 'alarm'):
        assert base[key][:9] == changed[key][:9]
    other = states.copy()
    other[6, 1:] = 2
    changed = replay(other, 'paid_watch')
    assert bool(base['rendezvous']['beacon_listen_masks'][6] & 1) == bool(changed['rendezvous']['beacon_listen_masks'][6] & 1)


def test_current_flags_cannot_change_receiver_plan_before_beacon():
    states = np.ones((8, 8), dtype=np.uint8)
    poisoned = states.copy()
    poisoned[6] = 2
    original = replay(states, 'paid_watch')
    changed = replay(poisoned, 'paid_watch')
    assert original['rendezvous']['plan_masks'][6] == changed['rendezvous']['plan_masks'][6] == 7


@pytest.mark.parametrize('policy', ['bad', 'fixed_sparse4'])
def test_invalid_rendezvous_policy_rejected(policy):
    with pytest.raises(ValueError):
        replay(np.ones((6, 8), dtype=np.uint8), policy)


@pytest.mark.parametrize('change', ['nodes', 'budget', 'beacon_shape', 'beacon_dtype', 'heartbeat', 'expiry'])
def test_invalid_rendezvous_inputs_rejected(change):
    states = np.ones((6, 8), dtype=np.uint8)
    empty = np.zeros(states.shape, dtype=bool)
    args = dict(budget=4, policy='positive_heartbeat', data_erased=empty, ack_erased=empty,
                rendezvous='paid_watch', beacon_erased=empty)
    if change == 'nodes':
        states = states[:, :7]
        args.update(data_erased=empty[:, :7], ack_erased=empty[:, :7], beacon_erased=empty[:, :7])
    elif change == 'budget':
        args['budget'] = 3
    elif change == 'beacon_shape':
        args['beacon_erased'] = empty[:, :7]
    elif change == 'beacon_dtype':
        args['beacon_erased'] = empty.astype(np.uint8)
    else:
        args[change] = 5
    with pytest.raises(ValueError):
        reporting_replay(states, **args)


def test_saved_flag_evaluation_48_rows_and_default_unchanged():
    hours, nodes = 30, 8
    stamps = [(datetime(2022, 1, 1) + timedelta(hours=h)).isoformat() for h in range(hours)]
    flags = np.ones((hours, nodes), dtype=np.uint8)
    flags[:24] = 0
    phase = {'hours': hours, 'node_ids': list(range(nodes)), 'timestamps_gmt': stamps,
             'local_flags': flags, 'truth_valid': [False] * 24 + [True] * 6,
             'truth_event': [False] * hours, 'local_sensing_successes': hours * nodes}
    phases = {'calibration': phase, 'probe': phase}
    args = {'seeds': (4, 5, 6), 'erasure_probabilities': (0., .2), 'budget': 4}
    old = evaluate_flag_reporting(phases, **args)
    assert old == evaluate_flag_reporting(phases, rendezvous=False, **args)
    result = evaluate_flag_reporting(phases, rendezvous=True, policies=(
        'fixed_dense', 'fixed_sparse2', 'fixed_sparse3', 'paid_watch'), control_policy='fixed_dense', **args)
    assert sum(len(p['rows']) for p in result['phases'].values()) == 48
    for phase in result['phases'].values():
        assert len(phase['comparisons']) == 18
        assert all('rendezvous' in row for row in phase['rows'])


def test_ack_clear_lease_allows_clearing_then_revokes_even_when_ack_lost():
    states = np.ones((7, 8), dtype=np.uint8)
    states[0:2, 0] = 2
    states[4:, 0] = 2
    ack = np.zeros(states.shape, dtype=bool)
    ack[2, 0] = True
    result = replay(states, 'ack_clear2', ack=ack)
    assert result['ack_masks'][0][0]
    assert result['send_masks'][2][0] and result['delivered_masks'][2][0]
    assert not result['ack_masks'][2][0]
    assert not result['send_masks'][4][0]
    assert result['rendezvous']['deferred_masks'][4] & 1
    assert result['rendezvous']['known_plan_masks'][6][0] == 3
    cost = result['rendezvous']['cost']
    assert cost['receiver_plan_updates'] == len(states)
    assert cost['lease_grants'] == 1 and cost['lease_revocations'] == 1
    assert cost['beacon_tx_bytes'] == cost['beacon_listen_attempts'] == 0


def test_ack_clear_lease_expires_at_exact_six_hour_boundary():
    from autorole.data.epa_aqs_pm25_rendezvous import Rendezvous

    control = Rendezvous('ack_clear2', (7, 8), 4, np.zeros((7, 8), dtype=bool))
    control.acknowledge(0, 0, 2)
    cache = np.zeros(8, dtype=np.uint8)
    flags = np.ones(8, dtype=np.uint8)
    pending = np.zeros(8, dtype=bool)
    control.begin(5, cache, flags, flags, pending)
    assert control.known_history[-1][0] == 63
    control.begin(6, cache, flags, flags, pending)
    assert control.known_history[-1][0] == 3


@pytest.mark.parametrize('reset', ['source', 'sink'])
def test_ack_clear_reset_does_not_hide_sleeping_sink_attempt(monkeypatch, reset):
    from autorole.data.epa_aqs_pm25_rendezvous import Rendezvous

    begin = Rendezvous.begin
    def reset_at_two(self, hour, cache, flags, ack_flags, pending):
        if hour == 2:
            if reset == 'source':
                self.lease_until[0] = -1
            else:
                cache[:] = 0
        return begin(self, hour, cache, flags, ack_flags, pending)
    monkeypatch.setattr(Rendezvous, 'begin', reset_at_two)
    states = np.ones((3, 8), dtype=np.uint8)
    states[:2, 0] = 2
    result = replay(states, 'ack_clear2')
    assert result['ack_masks'][0][0]
    if reset == 'source':
        assert not result['send_masks'][2][0]
    else:
        assert result['send_masks'][2][0] and not result['delivered_masks'][2][0]
        assert result['cost']['data_losses'] >= 1 and result['cost']['ack_timeouts'] >= 1
        assert result['rendezvous']['radio_tx_masks'][2][0] & 1
        assert result['rendezvous']['radio_rx_masks'][2][1] & 1


def test_ack_clear_prefix_and_sixty_row_matrix():
    states = np.ones((30, 8), dtype=np.uint8)
    states[0:2, 0] = 2
    changed = states.copy()
    changed[10:] = 2
    a, b = replay(states, 'ack_clear2'), replay(changed, 'ack_clear2')
    for key in ('send_masks', 'delivered_masks', 'ack_masks', 'cache_states', 'alarm'):
        assert a[key][:10] == b[key][:10]
    stamps = [(datetime(2022, 1, 1) + timedelta(hours=h)).isoformat() for h in range(30)]
    flags = np.ones((30, 8), dtype=np.uint8)
    flags[:24] = 0
    phase = {'hours': 30, 'node_ids': list(range(8)), 'timestamps_gmt': stamps,
             'local_flags': flags, 'truth_valid': [False] * 24 + [True] * 6,
             'truth_event': [False] * 30, 'local_sensing_successes': 240}
    result = evaluate_flag_reporting({'calibration': phase, 'probe': phase}, seeds=(4, 5, 6),
        erasure_probabilities=(0., .2), budget=4, rendezvous=True,
        policies=('fixed_dense', 'fixed_sparse2', 'fixed_sparse3', 'paid_watch', 'ack_clear2'),
        control_policy='fixed_dense')
    assert sum(len(p['rows']) for p in result['phases'].values()) == 60
    assert all(row['source_policy'] == 'positive_heartbeat'
               for phase in result['phases'].values() for row in phase['rows'])


def promise_states(hours=8):
    states = np.ones((hours, 8), dtype=np.uint8)
    states[:2, 0] = 2
    states[2:4, 1:3] = 2
    return states


def test_ack_promise_new_positive_and_binding_clear_hold():
    states = promise_states()
    promised = replay(states, 'ack_promise2')
    cleared = replay(states, 'ack_clear2')
    assert promised['ack_masks'][0][1] and promised['ack_masks'][0][2]
    assert promised['rendezvous']['offered_deadlines'][0][1] == 6
    assert promised['delivered_masks'][2][0]
    assert promised['delivered_masks'][2][1] and promised['delivered_masks'][2][2]
    assert not cleared['send_masks'][2][1] and not cleared['send_masks'][2][2]
    only_one = np.ones((8, 8), dtype=np.uint8)
    only_one[:2, 0] = 2
    one = replay(only_one, 'ack_promise2')
    assert one['delivered_masks'][2][0] and one['cache_states'][2][0] == 1
    # The hour-1 ACKs see origin 0 still POSITIVE and extend its initial deadline 6 to 7.
    assert one['rendezvous']['binding_sink_until'][2] == 7
    assert one['rendezvous']['awake_hours'][2:7] == [True] * 5
    assert one['rendezvous']['plan_masks'][7] == 3


def test_ack_promise_lost_ack_does_not_cancel_receiver_commitment():
    states = promise_states()
    ack = np.zeros(states.shape, dtype=bool)
    ack[0, 1] = True
    result = replay(states, 'ack_promise2', ack=ack)
    assert result['delivered_masks'][0][1] and not result['ack_masks'][0][1]
    assert result['rendezvous']['offered_deadlines'][0][1] == 6
    assert result['rendezvous']['binding_sink_until'][2] == 7
    assert not result['send_masks'][2][1] and result['send_masks'][2][2]
    cost = result['cost']
    assert result['wire']['ack_payload_bytes'] == 7 and result['wire']['ack_frame_bytes'] == 15
    assert cost['ack_tx_payload_bytes'] == 7 * cost['ack_tx_attempts']
    assert cost['ack_rx_payload_bytes'] == 7 * cost['ack_rx_successes']
    assert cost['ack_tx_bytes'] == 15 * cost['ack_tx_attempts']
    assert cost['ack_rx_bytes'] == 15 * cost['ack_rx_successes']


def test_ack_promise_deadline_expires_at_exact_hour():
    from autorole.data.epa_aqs_pm25_rendezvous import Rendezvous
    control = Rendezvous('ack_promise2', (7, 8), 4, np.zeros((7, 8), dtype=bool))
    control.known_until[0] = control.sink_until = 6
    cache = np.zeros(8, dtype=np.uint8)
    flags = np.ones(8, dtype=np.uint8)
    pending = np.zeros(8, dtype=bool)
    control.begin(5, cache, flags, flags, pending)
    assert control.awake[-1] and control.known_history[-1][0] == 63
    control.begin(6, cache, flags, flags, pending)
    assert control.plan == 3 and control.known_history[-1][0] == 3


def test_ack_promise_outstanding_tail_is_explicit_not_lifetime_cost():
    result = replay(np.full((2, 8), 2, dtype=np.uint8), 'ack_promise2')
    boundary = result['rendezvous']['boundary']
    assert boundary == {'phase_hours': 2, 'outstanding_promise_until': 7,
                        'unpaid_tail_hours': 5, 'costs_horizon_censored': True}


def test_ack_promise_known_awake_subset_of_actual_under_losses():
    rng = np.random.default_rng(913)
    for _ in range(5):
        states = rng.integers(0, 3, size=(24, 8), dtype=np.uint8)
        data = rng.random(states.shape) < .2
        ack = rng.random(states.shape) < .2
        rv = replay(states, 'ack_promise2', data=data, ack=ack)['rendezvous']
        assert all(not (known & ~actual) for actual, row in zip(rv['plan_masks'], rv['known_plan_masks'])
                   for known in row)


@pytest.mark.parametrize('reset', ['source', 'sink'])
def test_ack_promise_reset_charges_stale_attempt(monkeypatch, reset):
    from autorole.data.epa_aqs_pm25_rendezvous import Rendezvous
    begin = Rendezvous.begin
    def reset_at_two(self, hour, cache, flags, ack_flags, pending):
        if hour == 2:
            if reset == 'source':
                self.known_until[1] = -1
            else:
                self.sink_until = 0
                cache[:] = 0
        return begin(self, hour, cache, flags, ack_flags, pending)
    monkeypatch.setattr(Rendezvous, 'begin', reset_at_two)
    result = replay(promise_states(), 'ack_promise2')
    if reset == 'source':
        assert not result['send_masks'][2][1]
    else:
        assert result['send_masks'][2][1] and not result['delivered_masks'][2][1]
        assert result['rendezvous']['radio_tx_masks'][2][2] & (1 << 1)
        assert result['rendezvous']['radio_rx_masks'][2][3] & (1 << 1)
        assert result['cost']['data_losses'] >= 1 and result['cost']['ack_timeouts'] >= 1


def test_ack_promise_prefix_and_seventy_two_row_matrix():
    states = promise_states(30)
    changed = states.copy()
    changed[10:] = 2
    a, b = replay(states, 'ack_promise2'), replay(changed, 'ack_promise2')
    for key in ('send_masks', 'delivered_masks', 'ack_masks', 'cache_states', 'alarm'):
        assert a[key][:10] == b[key][:10]
    stamps = [(datetime(2022, 1, 1) + timedelta(hours=h)).isoformat() for h in range(30)]
    flags = np.ones((30, 8), dtype=np.uint8)
    flags[:24] = 0
    phase = {'hours': 30, 'node_ids': list(range(8)), 'timestamps_gmt': stamps,
             'local_flags': flags, 'truth_valid': [False] * 24 + [True] * 6,
             'truth_event': [False] * 30, 'local_sensing_successes': 240}
    result = evaluate_flag_reporting({'calibration': phase, 'probe': phase}, seeds=(4, 5, 6),
        erasure_probabilities=(0., .2), budget=4, rendezvous=True,
        policies=('fixed_dense', 'fixed_sparse2', 'fixed_sparse3', 'paid_watch', 'ack_clear2', 'ack_promise2'),
        control_policy='fixed_dense')
    assert sum(len(p['rows']) for p in result['phases'].values()) == 72
    assert all(row['source_policy'] == 'positive_heartbeat'
               for phase in result['phases'].values() for row in phase['rows'])
