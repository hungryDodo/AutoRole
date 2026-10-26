from pathlib import Path
import struct
import sys
import urllib.error

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/data'))
from inspect_dipco_headers import exact_header_range, parse_header


def header(**changes):
    fields=dict(riff=b'RIFF',size=57618036,wave=b'WAVE',fmt=b'fmt ',fmt_size=16,pcm=1,channels=1,
                rate=16000,byte_rate=32000,align=2,bits=16,data=b'data',nbytes=57618000)
    fields.update(changes)
    return struct.pack('<4sI4s4sIHHIIHH4sI',*fields.values())


def test_header_preserves_recording_units_without_opening_samples():
    result=parse_header(header(),57618044)
    assert result['sample_frames']==28809000 and result['duration_seconds']==1800.5625
    assert not result['waveform_samples_decoded'] and not result['full_file_sha256_verified']


@pytest.mark.parametrize('changes',[{'pcm':3},{'channels':7},{'rate':48000},{'fmt_size':18},
                                   {'data':b'JUNK'},{'size':57618035},{'nbytes':57617999}])
def test_malformed_or_different_format_never_expands_header_read(changes):
    with pytest.raises(ValueError):parse_header(header(**changes),57618044)


class Response:
    status=206
    def __init__(self,content_length):
        self.headers={'Content-Range':'bytes 0-43/57618044'}
        if content_length is not None:self.headers['Content-Length']=content_length
        self.requests=[]
    def __enter__(self):return self
    def __exit__(self,*args):pass
    def read(self,n):
        self.requests.append(n)
        return (header()+b'FIRST_PCM_BYTE_MUST_REMAIN_UNREAD')[:n]


@pytest.mark.parametrize('content_length',[None,'45','43'])
def test_missing_or_wrong_length_is_rejected_without_any_body_read(content_length):
    response=Response(content_length)
    info,body=exact_header_range(lambda request,timeout:response,'https://huggingface.co/frozen.wav',57618044)
    assert info['error'] and body==b'' and response.requests==[]


def test_even_oversized_response_never_probes_first_sample_byte():
    response=Response('44')
    info,body=exact_header_range(lambda request,timeout:response,'https://huggingface.co/frozen.wav',57618044)
    assert response.requests==[44] and body==header() and info['size_bytes']==44


class RedirectBody:
    def __init__(self):self.reads=[];self.closed=False
    def read(self,*args):
        self.reads.append(args);raise AssertionError('redirect body must never be read')
    def close(self):self.closed=True


def test_explicit302_to206_counts_hops_without_draining_redirect_body():
    calls=[];redirect=RedirectBody();response=Response('44')
    def opener(request,timeout):
        calls.append(request.full_url)
        if len(calls)==1:raise urllib.error.HTTPError(request.full_url,302,'Found',{'Location':'https://us.aws.cdn.hf.co/frozen.wav?signed=query'},redirect)
        return response
    info,body=exact_header_range(opener,'https://huggingface.co/frozen.wav',57618044)
    assert body==header() and len(calls)==2 and len(info['hops'])==2
    assert redirect.closed and redirect.reads==[] and response.requests==[44]
    assert 'signed=query' not in str(info)


def test_redirect_request_limit_is_terminal_without_body_reads():
    streams=[]
    def opener(request,timeout):
        stream=RedirectBody();streams.append(stream)
        raise urllib.error.HTTPError(request.full_url,302,'Found',{'Location':'https://us.aws.cdn.hf.co/again'},stream)
    info,body=exact_header_range(opener,'https://huggingface.co/frozen.wav',57618044)
    assert info['error'] and body==b'' and len(streams)==3
    assert all(x.closed and not x.reads for x in streams)
