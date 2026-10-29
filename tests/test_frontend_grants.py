import hashlib
import struct
import pytest
from autorole.data import frontend_grants as g


def test_same_wire_budget_for_two_and_eight_bit_requests():
    assert g.REQUEST.size == 8 and g.TOKEN.size == 10
    for code in range(256):
        wire = g.request(0, 1, 3, 4, code)
        assert len(wire) == 8 and g.parse_request(wire) == (0, 1, 3, 4, code)
    assert g.parse_token(g.token(0, 1, 0, 1, 4)) == (0, 1, 0, 1, 4)
    with pytest.raises(ValueError): g.parse_request(b'\x00' * 8)
    with pytest.raises(ValueError): g.parse_token(b'\x00' * 10)


def test_cue_request_phase_and_transfer_delay_determine_actual_horizon():
    assert [g.earliest_grant_window(c, 0) - c for c in range(4)] == [4, 3, 2, 5]
    assert [g.earliest_grant_window(c, 1) - c for c in range(4)] == [5, 4, 3, 6]
    assert g.validate_request_send(g.request(0, 1, 3, 4, 2), 4, 4)[2] == 3
    with pytest.raises(ValueError): g.validate_request_send(g.request(0, 1, 4, 4, 2), 4, 4)
    with pytest.raises(ValueError): g.validate_request_send(g.request(0, 2, 3, 4, 2), 4, 4)


@pytest.mark.parametrize('case', g.cases(), ids=lambda x: x['name'])
def test_all_declared_control_traces_conserve_tokens_and_charge_copies(case):
    r = g.simulate(case); n, k, ticks = case['nodes'], case['tokens'], case['ticks']
    for row in r['trace']:
        assert len(row['owners']) == k and len(row['permitted_nodes']) <= k
        assert sum(owner is not None for owner in row['owners']) + len(row['inflight_tokens']) == k
        for dst, src, cue, seq, code in row['request_cache']:
            assert seq <= row['tick'] - 1 and cue == seq - 1
    cost = r['costs']
    assert cost['request_TX_bytes'] == 2 * n * (ticks - 1) * case['copies'] * 8
    assert cost['token_TX_bytes'] == len(case['transfers']) * case['copies'] * 10
    assert cost['reserved_RX_bytes'] == cost['request_TX_bytes'] + cost['token_TX_bytes']
    assert cost['reserved_RX_bytes'] == cost['within_horizon_request_RX_bytes'] + cost['within_horizon_token_RX_bytes'] + cost['pending_bytes']
    if case['name'] == 'colocation': assert cost['permitted_frontend_node_windows'] == 18
    else: assert cost['permitted_frontend_node_windows'] == k * (ticks - 3 * case['delay'])
    if case['copies'] == 2:
        assert cost['ignored_duplicate_tokens'] == len(case['transfers'])
        assert cost['ignored_duplicate_requests'] > 0
    assert hashlib.sha256(r['token_stream']).hexdigest() == r['token_sha256']


@pytest.mark.parametrize('events', [
    [(4, g.token(1, 2, 0, 1, 4))],                 # Nonowner.
    [(4, g.token(0, 2, 0, 1, 4))],                 # Nonneighbor.
    [(3, g.token(0, 1, 0, 1, 3))],                 # Not slow boundary.
    [(4, g.token(0, 1, 0, 2, 4))],                 # Wrong epoch.
    [(4, g.token(0, 1, 0, 1, 5))],                 # Wrong source tick.
    [(4, g.token(0, 1, 0, 1, 4)), (4, g.token(0, 1, 0, 1, 4))],
])
def test_invalid_control_actions_rejected_before_extra_permission(events):
    case = g.cases()[0]
    with pytest.raises(ValueError): g.simulate(case, transfer_packets=events)


def test_epoch_history_is_not_erased_when_forwarding():
    case = g.cases()[2]  # d1, single packet copy.
    r = g.simulate(case)
    # Three successive owners, transfer gap at4/8/12, reception at5/9/13.
    assert r['trace'][4]['owners'] == [None] and r['trace'][5]['owners'] == [1]
    assert r['trace'][8]['owners'] == [None] and r['trace'][9]['owners'] == [2]
    assert r['trace'][13]['owners'] == [3]
    late = dict(g.cases()[3], duplicate_lag=4)
    r = g.simulate(late)
    assert r['trace'][9]['owners'] == [2] and r['trace'][13]['owners'] == [3]
    assert r['costs']['ignored_duplicate_tokens'] == 2
    assert any(bytes.fromhex(wire)[0] == 2 for _, wire in r['pending'])


def test_separate_literal_replay_matches_all_control_fields():
    import importlib.util
    from pathlib import Path
    import sys
    root = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(root / 'scripts/data'))
    spec = importlib.util.spec_from_file_location('grant_replay', root / 'scripts/data/replay_frontend_grants.py')
    replay = importlib.util.module_from_spec(spec); spec.loader.exec_module(replay)
    for case, reference in zip(g.cases(), replay.expected_cases()):
        actual = g.simulate(case); req, tok, trace, costs, pending = replay.expected(reference)
        assert actual['request_stream'] == req and actual['token_stream'] == tok
        assert actual['trace'] == trace and actual['pending'] == pending
        assert all(actual['costs'][key] == value for key, value in costs.items())
