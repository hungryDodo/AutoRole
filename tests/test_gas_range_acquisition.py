"""Synthetic decoded response objects; no HTTP sockets or native data."""
import hashlib
from http.client import IncompleteRead
from io import BytesIO
import json
import socket
import time
from types import SimpleNamespace

import pytest
from scripts.data import acquire_gas_ranges as instrument
from scripts.data import gas_range_protocol as policy


def _auth(root):
    return dict(source='explicit_owner_reply',scope=instrument.SCOPE,quoted_reply='synthetic authorization only',
        old_partials_preserved=True,no_automatic_retry=True,maximum_requests=policy.MAX_REQUESTS,
        maximum_body_bytes=policy.MAX_BYTES,maximum_seconds=policy.WALL_SECONDS,operation_id='synthetic-bound-range',
        authorized_destination=str((root/'body.part').resolve()),authorized_evidence_dir=str((root/'operation').resolve()))


@pytest.fixture(autouse=True)
def no_sockets(monkeypatch):
    monkeypatch.setattr(socket,'create_connection',lambda *a,**k:pytest.fail('socket access forbidden'))


class Reply(BytesIO):
    status=206;url=policy.URL
    def __init__(self,body,headers,*,partial=False):
        super().__init__(body);self.headers=headers;self.read_calls=[];self.partial=partial
    def read(self,amount=-1):
        self.read_calls.append(amount)
        if self.partial:
            self.partial=False;raise IncompleteRead(super().read(min(amount,3)),amount)
        return super().read(amount)


class Server:
    def __init__(self,body,*,framing='length',variant=None,evidence=None):
        self.body=body;self.framing=framing;self.variant=variant;self.calls=[];self.replies=[];self.evidence=evidence
    def __call__(self,request,timeout):
        headers={k.lower():v for k,v in request.header_items()}
        start,end=map(int,headers['range'].removeprefix('bytes=').split('-'))
        index=len(self.calls)
        if self.evidence is not None:
            assert (self.evidence/f'request{index:04d}.json').exists()
            checkpoint=json.loads((self.evidence/'checkpoint.json').read_text())
            assert checkpoint['pending_request']==index and checkpoint['requests_consumed']==index+1
        assert request.full_url==policy.URL and request.get_method()=='GET'
        assert headers['accept-encoding']=='identity' and 0<timeout<=120
        assert ('if-range'in headers)==(index>0)
        if index:assert headers['if-range']=='"fixture-v1"'
        self.calls.append(dict(start=start,end=end,headers=headers))
        response_headers={'Content-Range':f'bytes {start}-{end}/{len(self.body)}','ETag':'"fixture-v1"'}
        data=self.body[start:end+1]
        if self.framing=='length':response_headers['Content-Length']=str(len(data))
        elif self.framing=='chunked':response_headers['Transfer-Encoding']='chunked'
        reply=Reply(data,response_headers,partial=self.variant=='partial'and index==1)
        if self.variant in('ignored','weak','duplicate','redirect','encoding'):
            if self.variant=='ignored':reply.status=200
            elif self.variant=='weak':response_headers['ETag']='W/"weak"'
            elif self.variant=='duplicate':reply.headers=list(response_headers.items())+[('etag','"fixture-v1"')]
            elif self.variant=='redirect':reply.url=policy.URL+'?other'
            else:response_headers['Content-Encoding']='gzip'
        elif index==1:
            if self.variant=='changed_tag':response_headers['ETag']='"new"'
            elif self.variant=='changed_total':response_headers['Content-Range']=f'bytes {start}-{end}/{len(self.body)+1}'
            elif self.variant=='truncated':reply=Reply(data[:-1],response_headers)
            elif self.variant=='surplus':reply=Reply(data+b'X',response_headers)
        self.replies.append(reply);return reply


def _run(tmp_path,server,authorization=None,**kwargs):
    return instrument.acquire_ranges(tmp_path/'body.part',tmp_path/'operation',_auth(tmp_path)if authorization is None else authorization,
        opener=server,disk_usage=lambda _:SimpleNamespace(free=policy.MIN_FREE),**kwargs)


@pytest.mark.parametrize('framing',['length','chunked','close'])
def test_contiguous_ranges_exact_bytes_checkpoint_and_no_native_admission(tmp_path,monkeypatch,framing):
    monkeypatch.setattr(policy,'CHUNK_BYTES',64);body=bytes(range(256))*3
    server=Server(body,framing=framing,evidence=tmp_path/'operation');result=_run(tmp_path,server)
    assert result['transport_complete']and result['complete']and not result['native_admission']
    assert (tmp_path/'body.part').read_bytes()==body and result['sha256']==hashlib.sha256(body).hexdigest()
    assert result['returned_sha256']==result['sha256']
    assert result['application_returned_bytes']==result['retained_bytes']==len(body)
    assert result['requests_consumed']==1+(len(body)-1+63)//64
    assert server.calls[0]['start']==server.calls[0]['end']==0 and server.calls[1]['start']==1
    assert all(reply.closed for reply in server.replies)
    checkpoint=json.loads((tmp_path/'operation/checkpoint.json').read_text())
    assert checkpoint['pending_request']is None and not checkpoint['automatic_restart_allowed']
    assert (tmp_path/'body.part').stat().st_mode&0o777==0o600
    with pytest.raises(ValueError):_run(tmp_path,server)


@pytest.mark.parametrize('kind',['missing','old_scope','lowdisk','destination','evidence'])
def test_resource_or_authority_refusal_never_opens_response(tmp_path,kind):
    authorization=_auth(tmp_path)
    if kind=='missing':authorization={}
    elif kind=='old_scope':authorization['scope']='uci251_one_recovery_8GiB_7200s_after_terminal_timeout'
    elif kind=='destination':(tmp_path/'body.part').write_bytes(b'keep')
    elif kind=='evidence':(tmp_path/'operation').mkdir()
    def forbidden(*a,**k):pytest.fail('opener called')
    with pytest.raises(ValueError):instrument.acquire_ranges(tmp_path/'body.part',tmp_path/'operation',authorization,
        opener=forbidden,disk_usage=lambda _:SimpleNamespace(free=1 if kind=='lowdisk'else policy.MIN_FREE))


@pytest.mark.parametrize('variant',['ignored','weak','duplicate','redirect','encoding'])
def test_bad_initial_headers_never_read_body_or_retry(tmp_path,variant):
    server=Server(b'P'*100,variant=variant);result=_run(tmp_path,server)
    assert not result['complete']and result['requests_consumed']==1 and result['application_returned_bytes']==0
    assert len(server.replies)==1 and server.replies[0].read_calls==[]and server.replies[0].closed


@pytest.mark.parametrize('variant',['changed_tag','changed_total','truncated','surplus','partial'])
def test_late_failure_preserves_prefix_and_stops_without_replay(tmp_path,monkeypatch,variant):
    monkeypatch.setattr(policy,'CHUNK_BYTES',16);body=b'P'+bytes(range(100));server=Server(body,variant=variant)
    result=_run(tmp_path,server);assert not result['complete']and result['requests_consumed']==2
    assert result['pending_request']==1 and not result['additional_retry_allowed']
    assert (tmp_path/'body.part').read_bytes()==body[:result['retained_bytes']]
    assert result['sha256']==hashlib.sha256((tmp_path/'body.part').read_bytes()).hexdigest()
    assert all(reply.closed for reply in server.replies)
    if variant in('changed_tag','changed_total'):assert server.replies[1].read_calls==[]and result['retained_bytes']==1
    if variant=='surplus':
        assert result['application_returned_bytes']==result['retained_bytes']+1
        assert (tmp_path/'operation/unexpected0001.bin').read_bytes()==b'X'
    if variant=='partial':assert result['retained_bytes']==4 and 'IncompleteRead'in result['failure']
    assert result['durable_prefix_bytes']==(4 if variant=='partial'else 1)
    assert result['uncertain_retained_suffix_bytes']==result['retained_bytes']-result['durable_prefix_bytes']


def test_request_budget_and_global_failure_byte_cap(tmp_path,monkeypatch):
    monkeypatch.setattr(policy,'MAX_REQUESTS',2);monkeypatch.setattr(policy,'CHUNK_BYTES',8)
    server=Server(b'P'*100);result=_run(tmp_path,server)
    assert not result['complete']and result['requests_consumed']==2 and len(server.calls)==2
    assert 'request budget'in result['failure']


def test_absolute_deadline_interrupts_blocked_opener_and_keeps_reservation(tmp_path,monkeypatch):
    real_deadline=instrument.operation_deadline
    monkeypatch.setattr(instrument,'operation_deadline',lambda seconds:real_deadline(.03))
    def blocked(*a,**k):time.sleep(.5);pytest.fail('absolute deadline did not interrupt')
    result=_run(tmp_path,blocked)
    assert not result['complete']and result['requests_consumed']==1 and result['elapsed_seconds']<.3
    assert 'deadline'in result['failure']and result['pending_request']==0


def test_atomic_checkpoint_failure_cannot_leave_complete_true(tmp_path,monkeypatch):
    original=instrument.durable_json
    def fail_checkpoint(folder,name,value,**kwargs):
        if name=='checkpoint.json'and value['status']=='transport_complete_not_archive_admission':raise OSError('injected checkpoint commit failure')
        return original(folder,name,value,**kwargs)
    monkeypatch.setattr(instrument,'durable_json',fail_checkpoint)
    result=_run(tmp_path,Server(b'P'*20))
    assert not result['complete']and not result['transport_complete']and 'checkpoint'in result['failure']


def test_same_receipt_cannot_be_substituted_to_fresh_paths(tmp_path):
    first=tmp_path/'first';other=tmp_path/'other';first.mkdir(mode=0o700);other.mkdir(mode=0o700)
    authorization=_auth(first);result=_run(first,Server(b'P'*20),authorization)
    assert result['transport_complete']
    with pytest.raises(ValueError,match='paths differ'):_run(other,lambda *a,**k:pytest.fail('receipt reused'),authorization)
    assert not(other/'operation').exists()and not(other/'body.part').exists()


@pytest.mark.parametrize('fail_creation_sync',[False,True])
def test_new_directory_entries_are_synced_before_first_opener(tmp_path,monkeypatch,fail_creation_sync):
    original=instrument.fsync_directory;parent_syncs=[]
    def tracked(path):
        if path==tmp_path:
            parent_syncs.append((tmp_path/'body.part').exists())
            if fail_creation_sync:raise OSError('injected creation directory sync failure')
        return original(path)
    monkeypatch.setattr(instrument,'fsync_directory',tracked)
    server=Server(b'P'*20)
    def opened(*a,**kwargs):
        assert parent_syncs[:2]==[False,True]
        return server(*a,**kwargs)
    if fail_creation_sync:
        with pytest.raises(OSError):_run(tmp_path,opened)
        assert not server.calls
    else:assert _run(tmp_path,opened)['transport_complete']


def test_absolute_deadline_also_interrupts_body_read(tmp_path,monkeypatch):
    real_deadline=instrument.operation_deadline
    monkeypatch.setattr(instrument,'operation_deadline',lambda seconds:real_deadline(.03))
    server=Server(b'P'*20);original=Reply.read
    def blocked(self,amount=-1):time.sleep(.5);return original(self,amount)
    monkeypatch.setattr(Reply,'read',blocked)
    result=_run(tmp_path,server)
    assert not result['complete']and result['elapsed_seconds']<.3 and result['durable_prefix_bytes']==0
    assert len(server.calls)==1 and server.replies[0].closed and 'deadline'in result['failure']


def test_body_write_failure_counts_returned_bytes_and_marks_only_durable_prefix(tmp_path,monkeypatch):
    original=instrument.os.fdopen
    class FailedBody:
        def __init__(self,target):self.target=target
        def __enter__(self):return self
        def __exit__(self,*args):self.target.close()
        def fileno(self):return self.target.fileno()
        def write(self,data):return 0
    def fdopen(fd,*args,**kwargs):
        target=original(fd,*args,**kwargs)
        return FailedBody(target)if kwargs.get('buffering')==0 else target
    monkeypatch.setattr(instrument.os,'fdopen',fdopen)
    result=_run(tmp_path,Server(b'P'*20))
    assert not result['complete']and result['requests_consumed']==1
    assert result['application_returned_bytes']==1 and result['retained_bytes']==result['durable_prefix_bytes']==0
    assert result['returned_sha256']==hashlib.sha256(b'P').hexdigest()
    assert 'write made no progress'in result['failure']


def test_interrupted_write_bookkeeping_records_actual_uncertain_suffix(tmp_path,monkeypatch):
    original=instrument.os.fdopen
    class InterruptedBody:
        def __init__(self,target):self.target=target
        def __enter__(self):return self
        def __exit__(self,*args):self.target.close()
        def fileno(self):return self.target.fileno()
        def write(self,data):
            self.target.write(data)
            raise TimeoutError('synthetic interruption after actual write before counters')
    def fdopen(fd,*args,**kwargs):
        target=original(fd,*args,**kwargs)
        return InterruptedBody(target)if kwargs.get('buffering')==0 else target
    monkeypatch.setattr(instrument.os,'fdopen',fdopen)
    result=_run(tmp_path,Server(b'P'*20))
    assert not result['complete']and not result['bookkeeping_consistent']
    assert result['retained_size_after_close']==1 and result['retained_bytes']==result['durable_prefix_bytes']==0
    assert result['durable_prefix_sha256']==hashlib.sha256(b'').hexdigest()
    assert result['uncertain_retained_suffix_bytes']==1 and result['sha256']is None
    checkpoint=json.loads((tmp_path/'operation/checkpoint.json').read_text())
    assert not checkpoint['bookkeeping_consistent']and checkpoint['observed_retained_bytes']==1
