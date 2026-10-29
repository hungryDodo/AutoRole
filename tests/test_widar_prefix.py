"""Synthetic RED contracts for bounded Widar prefix parsing."""
import math
import numpy as np
import pytest
from autorole.data.widar_frontend import parse_stream,windows_through


def record(t,counter):
    payload=bytearray(192);bit=0
    for _ in range(30):
        bit+=3
        for values in ((30,3),(5,20),(-7,4)):
            for value in values:
                for shift in range(8):payload[(bit+shift)//8]|=((value&255)>>shift&1)<<((bit+shift)%8)
                bit+=8
    metadata=((t%2**32).to_bytes(4,'little')+(counter%65536).to_bytes(2,'little')+b'\0\0'+bytes([3,1,200,201,202,129,35,36])+b'\xc0\0\x01\x01')
    return b'\0\xd5\xbb'+metadata+payload


def raw(times):return b''.join(record(t,i) for i,t in enumerate(times))


def test_cutoff_decodes_no_future_csi_and_retains_explicit_later_header_coverage(monkeypatch):
    import autorole.data.widar_frontend as front
    calls=[];original=front.decode_first_record
    def counted(frame):calls.append(frame);return original(frame)
    monkeypatch.setattr(front,'decode_first_record',counted)
    stream=parse_stream(raw((0,500000,1000001,1500000)),cutoff_us=1000000)
    assert len(stream.canonical_i8)==2 and len(calls)==2
    assert stream.coverage_first_later_header and stream.coverage_cutoff_us==1000000


def test_exact_endpoint_coverage_needs_no_later_packet_and_windows_are_explicit():
    stream=parse_stream(raw((0,100000,500000,1000000)),cutoff_us=1000000)
    assert stream.coverage_exact_endpoint and not stream.coverage_first_later_header
    assert np.array_equal(windows_through(stream,1000000),np.arange(1,11)*100000)


def test_insufficient_coverage_fails_before_future_csi_decode(monkeypatch):
    import autorole.data.widar_frontend as front
    monkeypatch.setattr(front,'decode_first_record',lambda _:(_ for _ in ()).throw(AssertionError('must not decode future')))
    with pytest.raises(ValueError,match='coverage'):
        parse_stream(raw((0,500000)),cutoff_us=1000000)


def test_timestamp_wrap_and_gap_qualification_apply_while_scanning_headers():
    stream=parse_stream(raw((2**32-500,500,1000500)),cutoff_us=1000)
    assert stream.elapsed_us.tolist()==[0,1000]
    with pytest.raises(ValueError,match='timestamp'):
        parse_stream(raw((0,1000001)),cutoff_us=1000000)


def test_default_parse_stream_remains_full_backward_compatible():
    stream=parse_stream(raw((0,1000,2000)))
    assert len(stream.headers)==3 and stream.coverage_cutoff_us is None
    with pytest.raises(ValueError,match='deadline'):
        windows_through(stream,100000)


def test_tail_after_first_later_header_is_not_an_eligibility_dependency():
    good=raw((0,500000,1000001,1500000));boundary=3*len(record(0,0))
    a=parse_stream(good,cutoff_us=1000000)
    b=parse_stream(good[:boundary]+b'\xff\xff\xff',cutoff_us=1000000)
    assert np.array_equal(a.elapsed_us,b.elapsed_us) and np.array_equal(a.canonical_i8,b.canonical_i8)


def test_prefix_at_clamps_prior_cutoff_coverage_before_endpoint_generation():
    stream=parse_stream(raw((0,500000,1000001)),cutoff_us=1000000)
    prefix=stream.prefix_at(500000)
    assert prefix.coverage_cutoff_us==500000
    with pytest.raises(ValueError,match='coverage'):
        windows_through(prefix,1000000)
