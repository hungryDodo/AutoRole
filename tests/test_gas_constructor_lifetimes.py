import numpy as np
import pytest
from copy import deepcopy
from autorole.models.gas_validation_payloads import ValidationPayloadObserver
from autorole.models.gas_constructor_lifetimes import validate_constructor_lifetimes
from autorole.models.gas_incremental import _fixed_affine
from autorole.models.gas_training import initialize,export
from autorole.data.gas_wire import CausalBeliefState


@pytest.mark.parametrize('strided',[False,True])
def test_model_copy_and_belief_producer_last_use_are_observed(strided):
    model=export('cheap',initialize('cheap',0)['params'])
    if strided:
        model['W']=np.repeat(model['W'],2,axis=0)[::2]
    with ValidationPayloadObserver()as observer:
        fixed=_fixed_affine(model);state=CausalBeliefState(typed_clock=True)
    record=observer.constructor_lifetimes.record()
    expected=[('model_contiguous_copy','weights',model['W'],not strided),
              ('model_contiguous_copy','bias',model['bias'],True),
              ('belief_initial_codes','initial_codes',np.full(10,26,dtype=np.uint8),False)]
    summary=validate_constructor_lifetimes(record,expected_bindings=expected)
    assert summary['copied_or_produced_arrays']==1+int(strided)
    assert summary['unreleased_produced_arrays']==0 and summary['added_traffic_bytes']==0
    bad=deepcopy(record);bad['events'].pop()
    with pytest.raises(ValueError):validate_constructor_lifetimes(bad,expected_bindings=expected)
