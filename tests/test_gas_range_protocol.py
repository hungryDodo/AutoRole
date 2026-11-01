"""Pure identity and budget invariants; no body, socket or archive access."""
import pytest
from scripts.data import gas_range_protocol as policy


def _headers():
    return {'Content-Range':'bytes 0-0/101','ETag':'"fixture-v1"','Content-Length':'1'}


@pytest.mark.parametrize('framing',['length','chunked','close'])
def test_initial_and_continuation_bind_exact_range_and_strong_tag(framing):
    headers=_headers()
    if framing!='length':headers.pop('Content-Length')
    if framing=='chunked':headers['Transfer-Encoding']='chunked'
    result=policy.validate_response(policy.request_spec(0),status=206,url=policy.URL,headers=headers)
    spec=policy.request_spec(1,total=result['total'],etag=result['etag'])
    result=policy.validate_response(spec,status=206,url=policy.URL,
        headers={'Content-Range':'bytes 1-100/101','ETag':'"fixture-v1"','Content-Length':'100'})
    assert (result['start'],result['end'],result['total'],result['length'])==(1,100,101,100)


def test_maximum_object_needs257_requests_and_leaves_one_global_failure_byte():
    offset=1;requests=1
    while offset<policy.MAX_OBJECT_BYTES:
        spec=policy.request_spec(offset,total=policy.MAX_OBJECT_BYTES,etag='"known"')
        assert spec.start==offset and spec.end-spec.start+1<=32<<20
        offset=spec.end+1;requests+=1
    assert offset==policy.MAX_BYTES-1 and requests==257==policy.MAX_REQUESTS
    assert offset+1==policy.MAX_BYTES


@pytest.mark.parametrize('field,value',[
    ('Content-Range',None),('Content-Range','bytes 1-1/101'),('Content-Range','bytes 0-1/101'),
    ('Content-Range','bytes 0-0/*'),('Content-Range','bytes 0-0/0'),('Content-Range','bytes 0-0/8589934592'),
    ('ETag',None),('ETag','W/"weak"'),('ETag','unquoted'),('ETag','"bad\r\ntag"'),
    ('Content-Encoding','gzip'),('Content-Type','multipart/byteranges'),('Content-Length','2'),
    ('Content-Length','1, 1'),('Transfer-Encoding','gzip'),('Transfer-Encoding','chunked')])
def test_invalid_identity_or_framing_is_refused(field,value):
    headers=_headers()
    if value is None:headers.pop(field,None)
    else:headers[field]=value
    with pytest.raises(ValueError):policy.validate_response(policy.request_spec(0),status=206,url=policy.URL,headers=headers)


@pytest.mark.parametrize('name',['ETag','Content-Range','Content-Length','Transfer-Encoding'])
def test_duplicate_case_insensitive_identity_headers_are_refused(name):
    pairs=list(_headers().items())
    if name=='Transfer-Encoding':pairs=[('Content-Range','bytes 0-0/101'),('ETag','"fixture-v1"'),(name,'chunked')]
    pairs.append((name.lower(),dict(pairs).get(name,'chunked')))
    with pytest.raises(ValueError,match='duplicate'):policy.validate_response(policy.request_spec(0),status=206,url=policy.URL,headers=pairs)


@pytest.mark.parametrize('kind',['status','url','tag','total'])
def test_changed_response_identity_is_refused(kind):
    spec=policy.request_spec(1,total=101,etag='"fixture-v1"')
    headers={'Content-Range':'bytes 1-100/101','ETag':'"fixture-v1"'}
    if kind=='tag':headers['ETag']='"changed"'
    if kind=='total':headers['Content-Range']='bytes 1-100/102'
    with pytest.raises(ValueError):policy.validate_response(spec,status=200 if kind=='status'else 206,
        url=policy.URL+'?redirect'if kind=='url'else policy.URL,headers=headers)


@pytest.mark.parametrize('offset,total,etag',[(True,None,None),(-1,None,None),(0,101,None),(0,None,'"tag"'),
    (1,None,None),(1,101,'W/"tag"'),(101,101,'"tag"'),(1,8589934592,'"tag"')])
def test_invalid_request_state_is_refused(offset,total,etag):
    with pytest.raises(ValueError):policy.request_spec(offset,total=total,etag=etag)
