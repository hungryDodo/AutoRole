from copy import deepcopy

import numpy as np
import pytest

from autorole.models.gas_validation_dataflow import validate_accepted_validation_dataflow
from autorole.models.gas_validation_payloads import ValidationPayloadObserver
from autorole.models.int8_incremental import _input_codes


def _record():
    with ValidationPayloadObserver() as observer:
        _input_codes(np.array([0, 1], dtype=np.int8), 2)
    return observer.record()


def test_accepted_kernel_path_has_explicit_result_links():
    summary = validate_accepted_validation_dataflow(_record())
    assert summary["accepted_calls"] == 1
    assert summary["site_counts"]["kernel_input_validation"] == 1
    assert summary["intermediate_array_links"] == 2
    assert summary["complete_deployment_cost"] is False


@pytest.mark.parametrize("mutate", [
    lambda record: record["calls"][0].__setitem__("outcome", "raised"),
    lambda record: record["calls"][0]["events"][1]["operands"][0].__setitem__("storage_token", 999),
    lambda record: record["calls"][0]["events"][1]["operands"][0].__setitem__("hex", "ff" * 2),
    lambda record: record["calls"][0]["events"][2]["result"].__setitem__("hex", "01"),
])
def test_rejects_disconnected_mutated_or_rejected_paths(mutate):
    record = deepcopy(_record()); mutate(record)
    with pytest.raises(ValueError): validate_accepted_validation_dataflow(record)


def _all_source_sites():
    from autorole.models.gas_training import initialize, export
    from autorole.models.int8_linear import _validated_model
    from autorole.models.int8_mlp import _validate
    from autorole.models.gas_gate import _model, export_gate, quantize_probabilities
    from autorole.models.gas_policy import _codes
    from autorole.models.gas_prestimulus import _q20
    from autorole.data.gas_wire import _scale_vector
    cheap = export('cheap', initialize('cheap', 0)['params'])
    full = export('full', initialize('full', 0)['params'])
    gate = export_gate(dict(weights=np.linspace(-.01, .02, 30), bias=.001), fit_logit_max_abs_accumulator=100000)
    with ValidationPayloadObserver() as observer:
        _validated_model(cheap); _validate(full); _model(gate)
        _input_codes(np.zeros(32, np.int8), 32)
        _codes(np.zeros((60, 9, 32), np.int8)); _q20(np.zeros((9, 32), np.int8))
        _scale_vector([1., 2.]); quantize_probabilities([.1] * 10)
    return observer.record()


def test_finite_source_recipes_include_model_scalars_sequence_roots_and_guards():
    from autorole.models.gas_validation_replay import validate_validation_payloads
    record = _all_source_sites()
    assert not validate_validation_payloads(record)['residuals']
    result = validate_accepted_validation_dataflow(record)
    assert result['accepted_calls'] == 8


@pytest.mark.parametrize('site, name, change', [
    ('affine_model_validation', 'weights_scaled', lambda e: e['operands'].reverse()),
    ('affine_model_validation', 'weights_i64', lambda e: e['kwargs'].__setitem__('dtype', '<i4')),
    ('mlp_model_validation', 'w1_minus128', lambda e: e['operands'][1].__setitem__('value', -127)),
    ('mlp_model_validation', 'product_over', lambda e: e['result'].__setitem__('hex', '01')),
    ('receiver_scale_validation', 'nonpositive', lambda e: e['operands'][1].__setitem__('value', False)),
])
def test_exact_source_constants_order_dtype_and_product_guard_are_required(site, name, change):
    record = _all_source_sites()
    call = next(c for c in record['calls'] if c['site'] == site)
    event = next(e for e in call['events'] if e['name'] == name); change(event)
    with pytest.raises(ValueError): validate_accepted_validation_dataflow(record)


def test_individually_replayable_disconnected_mask_is_rejected():
    from autorole.models.gas_validation_payloads import validation_scope
    from autorole.models.gas_validation_replay import validate_validation_payloads
    with ValidationPayloadObserver() as observer:
        with validation_scope('kernel_input_validation') as v:
            q = v.asarray('codes', np.zeros(2, dtype=np.int8))
            producer = v.call('codes_minus128', 'equal', q, -128)
            disconnected = np.zeros(2, dtype=np.bool_)
            assert not v.call('codes_any', 'any', disconnected)
        del producer, disconnected, q
    record = observer.record()
    assert not validate_validation_payloads(record)['residuals']
    with pytest.raises(ValueError, match='named operand'):
        validate_accepted_validation_dataflow(record)
