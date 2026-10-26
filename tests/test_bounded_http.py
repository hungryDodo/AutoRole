from io import BytesIO
import urllib.error

import pytest

from autorole.data.bounded_http import hf_range_to_file


class Response:
    status=206
    def __init__(self,raw=b'abcd',headers=None):
        self.body=BytesIO(raw);self.reads=[]
        self.headers={'Content-Range':'bytes 44-47/100','Content-Length':'4'} if headers is None else headers
    def __enter__(self):return self
    def __exit__(self,*args):pass
    def close(self):self.body.close()
    def read(self,n):self.reads.append(n);return self.body.read(n)


def fetch(tmp_path,response):
    return hf_range_to_file(lambda request,timeout:response,'https://huggingface.co/frozen.wav',44,47,100,tmp_path/'body.bin')


def test_exact_range_stops_without_overflow_probe(tmp_path):
    response=Response(b'abcdFORBIDDEN_NEXT_SAMPLE')
    result=fetch(tmp_path,response)
    assert result['complete'] and (tmp_path/'body.bin').read_bytes()==b'abcd'
    assert response.reads==[4] and result['size_bytes']==4


@pytest.mark.parametrize('headers',[{}, {'Content-Range':'bytes 0-3/100','Content-Length':'4'},
                                     {'Content-Range':'bytes 44-47/100','Content-Length':'100'}])
def test_bad_response_identity_never_reads_body(tmp_path,headers):
    response=Response(headers=headers);result=fetch(tmp_path,response)
    assert not result['complete'] and not response.reads and not (tmp_path/'body.bin').exists()


def test_short_read_retains_exact_partial_bytes(tmp_path):
    response=Response(b'ab');result=fetch(tmp_path,response)
    assert not result['complete'] and result['size_bytes']==2
    assert (tmp_path/'body.bin').read_bytes()==b'ab'


def test_redirect_count_and_body_budget_are_separate(tmp_path):
    redirect=Response(b'NEVER_READ_REDIRECT');final=Response();calls=[]
    def opener(request,timeout):
        calls.append(request.full_url)
        if len(calls)==1:raise urllib.error.HTTPError(request.full_url,302,'Found',{'Location':'https://us.aws.cdn.hf.co/frozen?temporary=signed'},redirect)
        return final
    result=hf_range_to_file(opener,'https://huggingface.co/frozen.wav',44,47,100,tmp_path/'body.bin')
    assert result['complete'] and len(result['hops'])==2 and not redirect.reads and final.reads==[4]
    assert 'temporary=signed' not in str(result)


def test_unapproved_redirect_host_stops_before_next_request(tmp_path):
    calls=[]
    def opener(request,timeout):
        calls.append(request.full_url)
        raise urllib.error.HTTPError(request.full_url,302,'Found',{'Location':'https://unapproved.test/data'},Response())
    result=hf_range_to_file(opener,'https://huggingface.co/frozen.wav',44,47,100,tmp_path/'body.bin')
    assert not result['complete'] and len(calls)==1


def test_whole_file200_is_only_allowed_explicitly_for_complete_range(tmp_path):
    response=Response(b'abcd',{'Content-Length':'4'});response.status=200
    result=hf_range_to_file(lambda request,timeout:response,'https://huggingface.co/source.json',0,3,4,tmp_path/'all.json',allow_whole_file_response=True)
    assert result['complete'] and response.reads==[4]
    with pytest.raises(ValueError,match='complete range'):
        hf_range_to_file(None,'https://huggingface.co/source.json',1,3,4,tmp_path/'forbidden',allow_whole_file_response=True)
