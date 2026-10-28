import pathlib,sys
import numpy as np
import pytest
sys.path.insert(0,str(pathlib.Path(__file__).parents[1]/'scripts'/'data'))
import replay_casas_query_authority as replay

def test_independent_grant_layout_and_padding():
    raw=replay.grant(8,43,14,0)
    assert replay.unpack(raw)==(8,43,14,0)
    with pytest.raises(ValueError):replay.unpack((1<<43).to_bytes(6,'little'))

def test_persistent_and_explicit_schedules_are_local():
    pair=(2,8)
    assert len(replay.persistent(1,pair,0,0))==2
    assert replay.persistent(1,pair,0,1)==()
    assert len(replay.persistent(0,pair,0,15))==1
    assert replay.explicit(0,pair,40,0)==tuple(replay.grant(n,41,1,1) for n in replay.public_pair(pair,41,0))
    assert replay.explicit(0,pair,41,1)==()

def test_ledger_requires_future_received_tokens_and_expires():
    ledger=replay.Ledger();packet=replay.grant(4,11,2,1)
    ledger.receive((packet,),10);assert ledger.queries(10)==() and ledger.queries(11)==(4,)
    assert ledger.queries(13)==() and ledger.packed(13)[24:30]==b'\0'*6
    with pytest.raises(ValueError):ledger.receive((packet,),13)

@pytest.mark.parametrize('offset', [43, 86400])
@pytest.mark.parametrize('transport', ['persistent', 'explicit'])
@pytest.mark.parametrize('policy', ['static', 'cyclic', 'alternating'])
def test_synthetic_source_wire_token_receiver_and_cost_parity(tmp_path, offset, transport, policy):
    """Producer writes actual bytes; replay expectation is scalar Ledger + RefState."""
    ticks = 60
    on = np.full((ticks, 31), 65535, np.uint16)
    off = np.full((ticks, 31), 17, np.uint16)
    labels = (np.arange(ticks, dtype=np.int64) % 11)
    scored = np.zeros(ticks, bool); scored[[0, 1, 16, 29, 30, 41, 59]] = True
    actual = replay.run.simulate(tmp_path, on, off, labels, scored, (2, 8), offset, transport, policy)
    features, y, costs, modes = replay.verify_trace(tmp_path, on, off, labels, scored, (2, 8), offset,
                                                     transport, policy, None, actual, [])
    assert features.shape == (int(scored.sum()), 806)
    assert np.array_equal(y, labels[scored]) and len(modes) == 2
    assert costs == actual['costs']
