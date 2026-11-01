from copy import deepcopy
import pytest
import numpy as np

from autorole.data.gas_nullable_clock import NullableU32Clock, validate_nullable_clock


def test_none_zero_and_max_have_distinct_typed_states():
    clock = NullableU32Clock(); assert clock.read() is None
    clock.set(np.uint32(0)); assert clock.read() == 0
    clock.set(0xffffffff); assert clock.read() == 0xffffffff
    clock.set(None); assert clock.read() is None
    _, summary = validate_nullable_clock(clock.record())
    assert summary["capacity_bytes"] == 5


def test_invalid_set_is_atomic_and_record_tampering_rejects():
    clock = NullableU32Clock(); before = clock.record()
    for value in (True, -1, 1 << 32):
        with pytest.raises(ValueError): clock.set(value)
    assert clock.record() == before
    clock.set(None); record = clock.record()
    for mutate in (lambda r: r["operations"][1]["events"].pop(), lambda r: r.__setitem__("capacity_bytes", 4), lambda r: r["operations"][0].__setitem__("stateafter_sha256", "0" * 64)):
        bad = deepcopy(record); mutate(bad)
        with pytest.raises(ValueError): validate_nullable_clock(bad)


def test_clock_views_alias_one_store_and_scope_cannot_be_relabelled():
    clock=NullableU32Clock();clock.set(0);clock.read()
    assert clock._state.nbytes==5
    assert np.shares_memory(clock._value_view,clock._state)and np.shares_memory(clock._valid_view,clock._state)
    for mutate in [lambda r:r.__setitem__('capacity_bytes',5.0),
                   lambda r:r.__setitem__('scope','complete physical memory'),
                   lambda r:r.__setitem__('excludes','nothing'),
                   lambda r:r['operations'][1].__setitem__('result',False)]:
        bad=clock.record();mutate(bad)
        with pytest.raises(ValueError):validate_nullable_clock(bad)
    with pytest.raises(ValueError):validate_nullable_clock(NullableU32Clock().record(),[dict(op='read',result=None)])
