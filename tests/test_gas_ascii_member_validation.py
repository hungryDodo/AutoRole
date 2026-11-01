from copy import deepcopy
import pytest
from autorole.data.gas_ascii_member_parser import parse_ascii_member_token
from autorole.data.gas_ascii_member_validation import validate_ascii_member_record

def test_validator_accepts_producer_and_rejects_bindings():
    _, record=parse_ascii_member_token(b"1.0000005")
    assert validate_ascii_member_record(record)["result_microkohm"]==1000000
    for mutate in (lambda r:r.__setitem__("native_member_admission",True),lambda r:r["actual"]["events"].pop(),lambda r:r.__setitem__("token_sha256","0"*64)):
        bad=deepcopy(record);mutate(bad)
        with pytest.raises(ValueError):validate_ascii_member_record(bad)


def test_independent_loop_scalar_scope_and_stage_replay_rejects_forgery():
    _,record=parse_ascii_member_token(b'1.000000500001')
    for mutate in [lambda r:r['scalar_state'].__setitem__('effective_exponent',0),
                   lambda r:r['actual']['counts'].__setitem__('sticky_digit_checks',0),
                   lambda r:r['actual']['counts'].__setitem__('decimal_accumulate_steps',0),
                   lambda r:r.__setitem__('scope','physical RAM complete'),
                   lambda r:r['compatibility_counts'].__setitem__('integer_divisions',False),
                   lambda r:r['actual']['events'][0].__setitem__('bytes',1024.0)]:
        bad=deepcopy(record);mutate(bad)
        with pytest.raises(ValueError):validate_ascii_member_record(bad)
    with pytest.raises(ValueError)as failure:parse_ascii_member_token(b'1e+')
    bad=failure.value.parser_record;bad['error']['stage']='accepted'
    with pytest.raises(ValueError):validate_ascii_member_record(bad)


def test_fixed_reference_context_is_explicit_not_ambient_api_equivalence():
    from decimal import InvalidOperation,localcontext
    with localcontext()as context:
        context.traps[InvalidOperation]=False
        with pytest.raises(ValueError)as failure:parse_ascii_member_token(b'garbage')
        record=failure.value.parser_record
        assert record['reference_constraints']['InvalidOperation_trapped']is True
        assert validate_ascii_member_record(record)==record
