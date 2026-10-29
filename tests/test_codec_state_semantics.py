import pytest
from autorole.data.codec_state_semantics import delta_codebook,generic_codebook,layout_descriptor,pack_grant,raw_known_mask,trace,unpack_grant


def test_grant_is_canonical_and_next_odd_only():
    assert unpack_grant(pack_grant(3))==3
    with pytest.raises(ValueError): pack_grant(2)
    with pytest.raises(ValueError): unpack_grant(0x40)


def test_authorized_silence_resets_but_ungranted_silence_has_no_raw_meaning():
    F,U=delta_codebook(0); granted=trace((0,0,0,0,0,0),1,F,U); absent=trace((0,0,0,0,0,0),0,F,U)
    assert granted.records[1].queried and granted.records[1].data is None and granted.records[1].receiver_age==0
    assert not absent.records[1].queried


def test_delta_is_exactly_its_compiled_generic_descriptor():
    F,U=delta_codebook(5)
    assert trace((1,0,1,1,0,1),7,F,U)==trace((1,0,1,1,0,1),7,*generic_codebook(F|(U<<6)))


def test_known_mask_is_consensus_not_cache_validity():
    assert raw_known_mask({0,1,2,3})==0 and raw_known_mask({2,3})==1
    assert layout_descriptor()['host_abi_bytes']==6
