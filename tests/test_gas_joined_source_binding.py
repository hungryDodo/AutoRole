from copy import deepcopy
import hashlib
import numpy as np
import pytest
from autorole.models.gas_incremental import _fixed_affine
from autorole.models.gas_training import initialize, export
from autorole.models.gas_joined_payloads import JoinedPayloadTimeline
from autorole.models.gas_validation_payloads import ValidationPayloadObserver
from autorole.models.gas_joined_source_binding import _constructors, _site_counts, validate_joined_sources


def _fixture(strided=False):
    model = export('cheap', initialize('cheap', 0)['params'])
    if strided: model['W'] = np.repeat(model['W'], 2, axis=0)[::2]
    with JoinedPayloadTimeline() as timeline, ValidationPayloadObserver() as observer:
        _fixed_affine(model)
    copies = [{'op': 'allocate', 'component': 'model_contiguous_weights', 'bytes': 320}] if strided else []
    hashes = {name: hashlib.sha256(value.tobytes()).hexdigest() for name, value in [('weights', model['W']), ('bias', model['bias'])]}
    legacy = {'execution_buffers': {'kernel_setup': {'per_instance': [dict(kind='affine', node=0,
               setup={'snapshots': {'model_field_sha256': hashes}, 'bridge_buffers': {'events': copies}})]}},
              'ownership_execution': {'beliefs': []}}
    return dict(constructors=observer.constructor_lifetimes.record(), timeline=timeline.record()), legacy


@pytest.mark.parametrize('strided', [False, True])
def test_external_hash_copy_branch_and_actual_weak_last_use(strided):
    data, legacy = _fixture(strided)
    result = _constructors(data, legacy)
    assert result['bindings'] == 2
    assert result['copied_or_produced_arrays'] == result['produced_timeline_owners'] == int(strided)
    assert result['existing_traffic_recharged'] is False


@pytest.mark.parametrize('change', [
    lambda d: d['constructors']['bindings'].pop(),
    lambda d: d['constructors']['bindings'][0].__setitem__('aliases_source', True),
    lambda d: d['constructors']['bindings'][0].__setitem__('hex', '00' * 320),
    lambda d: d['constructors']['events'].pop(),
    lambda d: next(e for e in d['timeline']['events'] if e.get('role') == 'constructor.model_contiguous_copy').__setitem__('domain', 'external'),
])
def test_constructor_omission_wrong_source_alias_release_or_domain_rejected(change):
    data, legacy = _fixture(True); change(data)
    with pytest.raises(ValueError): _constructors(data, legacy)


def test_join_schema_cannot_omit_constructor_evidence():
    with pytest.raises(ValueError): validate_joined_sources(dict(frontend={}, timeline={}, validation={}), {})


def test_validation_counts_come_from_actual_instances_calls_and_fusions():
    legacy = {'raw_rollout_counters': {'mode': 'PRESTIMULUS_FULL'}, 'execution_buffers': {
        'kernel': {'per_instance': [{'kind': 'mlp'}] * 9, 'calls': [{}] * 9},
        'receiver': {'fusions': [{}]}}}
    assert _site_counts(legacy) == dict(kernel_input_validation=9, receiver_probability_validation=1,
        receiver_scale_validation=1, mlp_model_validation=11, prestimulus_row_validation=1)


def test_equal_values_do_not_replace_actual_list_root_with_an_array():
    from autorole.data.gas_wire import _scale_vector
    from autorole.models.gas_joined_source_binding import _root_representation
    with ValidationPayloadObserver() as observer: _scale_vector([1., 2.])
    call = observer.record()['calls'][0]
    expected = deepcopy(call['events'][0]['operands'][0])
    _root_representation(call, expected)
    call['events'][0]['operands'] = [deepcopy(call['events'][0]['result'])]
    call['events'][0]['result_aliases_operand'] = True
    with pytest.raises(ValueError, match='list root'): _root_representation(call, expected)


def test_equal_list_conversion_does_not_replace_actual_array_root():
    from autorole.models.int8_incremental import _input_codes
    from autorole.models.gas_joined_source_binding import _root_representation
    with ValidationPayloadObserver() as observer: _input_codes(np.zeros(2, np.int8), 2)
    call = observer.record()['calls'][0]; _root_representation(call)
    call['events'][0]['result_aliases_operand'] = False
    with pytest.raises(ValueError, match='ndarray root'): _root_representation(call)


@pytest.mark.parametrize('width', [91, True, 92.0])
def test_domain_report_enforces_qualified_width_boundary(width):
    from autorole.models.gas_joined_domain_costs import derive_joined_domain_report
    with pytest.raises(ValueError, match='width92'):
        derive_joined_domain_report({'frontend': {'expected_width': width}}, {}, original_rows=[])
