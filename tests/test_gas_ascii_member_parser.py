import pytest
from autorole.data.gas_ascii_member_parser import parse_ascii_member_token
from autorole.data.gas_frontend import provider_kohm_to_microkohm

def test_bounded_ascii_decimal_and_tiny_branch():
    assert parse_ascii_member_token(b"1.0000005")[0] == 1000000
    assert parse_ascii_member_token(b"1e-100")[0] == 0

def test_ascii_parser_rejects_invalid_and_overflow():
    with pytest.raises(ValueError): parse_ascii_member_token(b"1e+")
    with pytest.raises(ValueError): parse_ascii_member_token("1")
    with pytest.raises(OverflowError): parse_ascii_member_token(b"1e20")


@pytest.mark.parametrize('token',[b'0.00000051',b'0.0000005',b'0.0000015',b'1.00000050000000000000000001',
 b'9223372036854.775807',b'9223372036854.7758075',b'9999999999999.999999',b'1e-8',b'1e-9',
 b'1e999999999999999999',b'.1e1000000000000000000',b'.1e-1999999999999999997',
 b'_+1__e+_2',b'NaN123',b'sNaN001',b'--Inf',b'1'+b'0'*1024+b'e-2000',b'0'*8191+b'1'])
def test_reference_values_errors_and_compatibility_are_exact(token):
    counts={}
    try:expected=provider_kohm_to_microkohm(token.decode(),counters=counts)
    except(ValueError,OverflowError)as expected_error:
        with pytest.raises(type(expected_error))as actual:parse_ascii_member_token(token)
        assert str(actual.value)==str(expected_error)
        record=actual.value.parser_record
    else:
        actual,record=parse_ascii_member_token(token)
        assert actual==expected
    assert record['compatibility_counts']==counts
    assert record['actual']['known_peak_bytes']in(1024,1032)
    assert record['actual']['end_owned_bytes']==0 and record['actual']['weak_array_release_observed']is True


def test_member_interface_does_not_narrow_the_legacy_public_api():
    from decimal import Decimal
    for value in [1,Decimal('1'),(0,(1,),0),'١',' 1 ']:assert provider_kohm_to_microkohm(value)==1000000
    for value in [b' 1 ',b'1\x1c2','1',b'\xff']:
        with pytest.raises(ValueError):parse_ascii_member_token(value)


def test_legacy_values_list_is_gone_at_existing_release_boundary():
    import inspect
    from autorole.data.gas_streaming import GasStreamingFrontend
    class Observer:
        sample_active=True
        def parser_observation(self,**kwargs):pass
        def consume_values(self,count):
            caller=inspect.currentframe().f_back
            assert caller.f_code.co_name=='consume_sample'and'values'not in caller.f_locals
            assert count==8 and frontend._current_count==0
    frontend=GasStreamingFrontend(raw_observer=Observer());frontend.consume_sample(['100']*8)
    assert frontend.counters['samples']==1
