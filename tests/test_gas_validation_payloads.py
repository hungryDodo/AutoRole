"""Actual weak lifetimes, aliases and source short-circuit observation."""
from copy import deepcopy
import weakref
import numpy as np
import pytest

from autorole.models.gas_validation_payloads import ValidationPayloadObserver, validation_scope
from autorole.models.int8_incremental import _input_codes
from autorole.models.gas_gate import _model, quantize_probabilities
from autorole.data.gas_wire import _scale_vector


def test_identity_conversion_has_no_invented_payload_read_or_write():
    original=np.arange(32,dtype=np.int8)
    with ValidationPayloadObserver()as observer:
        assert _input_codes(original,32)is original
    record=observer.record();events=record['calls'][0]['events']
    assert events[0]['op']=='asarray'and events[0]['result_aliases_operand']is True
    assert events[0]['logical_read_bytes']==events[0]['logical_write_bytes']==0
    assert record['logical_read_bytes']==64 and record['logical_write_bytes']==32
    assert record['peak_produced_storage_bytes']==32
    assert all(row['ownership']=='borrowed'for row in record['live_storage'])


@pytest.mark.parametrize('value',[np.zeros((2,16),dtype=np.int8),np.zeros(32,dtype=np.int32)])
def test_bad_shape_or_dtype_prevents_mask_execution(value):
    with ValidationPayloadObserver()as observer:
        with pytest.raises(ValueError):_input_codes(value,32)
    call=observer.record()['calls'][0]
    assert [event['op']for event in call['events']]==['asarray']and call['outcome']=='raised'


def test_nonfinite_probability_rejects_before_range_masks():
    values=np.full(10,.1);values[0]=np.nan
    with ValidationPayloadObserver()as observer:
        with pytest.raises(ValueError):quantize_probabilities(values)
    assert [e['op']for e in observer.record()['calls'][0]['events']]==['asarray','isfinite','all']


def test_scale_conversion_remains_live_after_validator_returns():
    with ValidationPayloadObserver()as observer:
        output=_scale_vector([1.,2.]);reference=weakref.ref(output)
        record=observer.record()
        produced=[v for v in record['live_storage']if v['ownership']=='produced']
        assert len(produced)==1 and produced[0]['bytes']==16
        del output
        assert reference()is None
    assert not observer.record()['live_storage']


def test_noncontiguous_alias_keeps_whole_original_owner_once():
    base=np.zeros(64,dtype=np.int8);view=base[::2]
    with ValidationPayloadObserver()as observer:assert _input_codes(view,32)is view
    record=observer.record()
    assert sum(e['bytes']for e in record['live_storage'])==64
    assert record['logical_read_bytes']==64 and record['logical_write_bytes']==32


def test_sessions_cannot_nest_and_do_not_retain_returned_arrays():
    with ValidationPayloadObserver()as observer:
        with pytest.raises(RuntimeError):
            with ValidationPayloadObserver():pass
        with validation_scope('test_return')as values:
            result=values.asarray('conversion',[1.,2.]);reference=weakref.ref(result)
    assert reference()is result and observer.record()['live_storage'][0]['ownership']=='produced'
    del result
    assert reference()is None and observer.record()['live_storage']==[]


def test_gate_exception_wrap_and_output_parity_are_preserved():
    model=dict(weights=np.arange(30,dtype=np.int8),bias=1,output_scale=1.,fit_logit_max_abs_accumulator=100)
    expected=_model(model)
    with ValidationPayloadObserver()as observer:actual=_model(model)
    assert np.array_equal(expected[0],actual[0])and expected[1:]==actual[1:]
    bad=deepcopy(model);bad['weights']=np.full(30,-128,dtype=np.int8)
    with ValidationPayloadObserver()as observer:
        with pytest.raises(ValueError,match='invalid gate model'):_model(bad)
    events=observer.record()['calls'][0]['events']
    assert [e['op']for e in events]==['asarray','less','any']


def test_cyclic_sequence_keeps_numpy_rejection_and_snapshots_are_bounded():
    from autorole.models.gas_validation_payloads import _value
    cycle=[];cycle.append(cycle)
    with pytest.raises(ValueError)as legacy:np.asarray(cycle)
    with ValidationPayloadObserver()as observer:
        with pytest.raises(ValueError)as actual:_scale_vector(cycle)
    assert str(actual.value)==str(legacy.value)
    assert observer.record()['calls'][0]['events']==[]
    assert _value([0]*4097)['kind']=='opaque'


def test_memoryview_scale_borrow_does_not_invent_destination_copy():
    source=np.asarray([1.,2.],dtype=np.float64)
    with ValidationPayloadObserver()as observer:result=_scale_vector(memoryview(source))
    event=observer.record()['calls'][0]['events'][0]
    assert np.shares_memory(source,result)and event['result_aliases_operand']is True
    assert event['logical_write_bytes']==event['logical_read_bytes']==0
    assert all(row['ownership']=='borrowed'for row in observer.record()['live_storage'])
