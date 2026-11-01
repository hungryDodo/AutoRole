from copy import deepcopy

import numpy as np
import pytest

from autorole.models.gas_validation_payloads import ValidationPayloadObserver
from autorole.models.gas_validation_replay import validate_validation_payloads
from autorole.models.int8_incremental import _input_codes


def _record():
    with ValidationPayloadObserver() as observer:
        assert _input_codes(np.array([0, 1], dtype=np.int8), 2).shape == (2,)
    return observer.record()


def test_replays_a_real_finite_validation_observation():
    record = _record()
    summary = validate_validation_payloads(record, expected_site_counts={'kernel_input_validation': 1})
    assert summary['events_replayed'] == 3
    assert summary['residuals'] == []
    assert summary['complete_deployment_cost'] is False


@pytest.mark.parametrize('mutate', [
    lambda r: r['calls'][0]['events'][0]['result'].__setitem__('dtype', '<i2'),
    lambda r: r['calls'][0]['events'].reverse(),
    lambda r: r['calls'][0]['events'][1].__setitem__('op', 'all'),
    lambda r: r.__setitem__('logical_read_bytes', 0),
    lambda r: r['storage_events'][0].__setitem__('bytes', 0),
    lambda r:next(e for e in r['storage_events']if e['operation']=='weak_release').__setitem__('bytes',0),
    lambda r:r['calls'][0].__setitem__('ordinal',False),
    lambda r:r.__setitem__('scope','invented complete physical RAM'),
    lambda r:r.__setitem__('existing_copy_and_probability_scale_traffic_recharged',True),
])
def test_rejects_tampered_observations(mutate):
    record = deepcopy(_record()); mutate(record)
    with pytest.raises(ValueError): validate_validation_payloads(record)
