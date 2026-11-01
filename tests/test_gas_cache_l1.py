import hashlib
from copy import deepcopy

import numpy as np
import pytest

from autorole.models.gas_cache_l1 import observe_cache_l1, validate_cache_l1


def test_extreme_strided_l1_replays_exactly():
    source = np.empty(64, dtype=np.int8)
    source[::2], source[1::2] = -127, 127
    left, right = source[::2], source[1::2]
    result, record = observe_cache_l1(left, right)
    assert result == 8128
    assert validate_cache_l1(record, hashlib.sha256(left.tobytes()).hexdigest(), hashlib.sha256(right.tobytes()).hexdigest(), result)["peak_live_bytes"] == 192


def test_l1_rejects_bad_inputs_and_tampered_order_or_value():
    with pytest.raises(ValueError): observe_cache_l1(np.zeros(32), np.zeros(32, dtype=np.int8))
    _, record = observe_cache_l1(np.zeros(32, dtype=np.int8), np.ones(32, dtype=np.int8))
    for mutate in (lambda r: r["events"].pop(), lambda r: r["events"][0].__setitem__("field", "alias"), lambda r: _rehash(r["events"][0])):
        bad = deepcopy(record); mutate(bad)
        with pytest.raises(ValueError): validate_cache_l1(bad)


def _rehash(event):
    payload = bytes([1]) * 32
    event["snapshot_hex"] = payload.hex(); event["sha256"] = hashlib.sha256(payload).hexdigest()


def test_l1_rejects_forged_scope_dtype_shape_and_numeric_types():
    _,record=observe_cache_l1(np.zeros(32,dtype=np.int8),np.ones(32,dtype=np.int8))
    for mutate in [lambda r:r.__setitem__('scope','physical RAM complete'),
                   lambda r:r.__setitem__('excludes','nothing'),
                   lambda r:r['events'][1].__setitem__('dtype','<i8'),
                   lambda r:r['events'][1].__setitem__('shape',[64]),
                   lambda r:r['events'][0].__setitem__('ordinal',False),
                   lambda r:r.__setitem__('result',True)]:
        bad=deepcopy(record);mutate(bad)
        with pytest.raises(ValueError):validate_cache_l1(bad)
