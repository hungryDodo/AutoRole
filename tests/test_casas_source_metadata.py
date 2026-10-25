from io import BytesIO
import json
from pathlib import Path
import struct
import sys
import zipfile

import pytest
import yaml

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/data'))
import inspect_casas_source as m


@pytest.fixture(autouse=True)
def synthetic_resources(monkeypatch):
    monkeypatch.setattr(m.archive,'establish_resources',lambda:None)
    monkeypatch.setattr(m.archive,'resource_gate',lambda:{'synthetic':True})
    # Production repository-output guard is covered by deployment tests; use
    # pytest-owned temporary directories for these byte-level HTTP fixtures.
    monkeypatch.setattr(m,'output_guard',lambda p:p)


def test_directory_only_never_requests_a_member_body(tmp_path,monkeypatch):
    f=BytesIO()
    with zipfile.ZipFile(f,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('aruba.txt','DO_NOT_DECODE_SENSOR_VALUES_OR_LABELS')
        z.writestr('milan.txt','OTHER_HOME_CLOSED')
    raw=f.getvalue();size=len(raw);monkeypatch.setattr(m,'SIZE',size);monkeypatch.setattr(m,'BASE',tmp_path)
    expected=m.archive.parse_eocd(raw[-22:],size);calls=[]
    class Response(BytesIO):
        status=206
        def getcode(self):return self.status
    def opener(request,timeout):
        a,b=map(int,request.headers['Range'].removeprefix('bytes=').split('-'));calls.append((a,b))
        assert (a,b) in [(size-22,size-1),(expected['offset'],expected['offset']+expected['size']-1)]
        r=Response(raw[a:b+1]);r.headers={'Content-Range':f'bytes {a}-{b}/{size}','Content-Length':str(b-a+1)};return r
    result=m.catalog({'access':{'maximum_central_directory_bytes':32768}},{},tmp_path/'catalog',opener)
    assert result['complete'] and len(calls)==2 and result['total_body_bytes']==22+expected['size']
    assert {e['name'] for e in result['entries']}=={'aruba.txt','milan.txt'}
    assert not result['member_bodies_requested'] and not result['native_task_admitted']
    assert all(b'DO_NOT_DECODE' not in p.read_bytes() for p in (tmp_path/'catalog').glob('*.bin'))


def test_full_response_refused_before_body_read_and_retained(tmp_path,monkeypatch):
    monkeypatch.setattr(m,'BASE',tmp_path)
    class Response:
        status=200;headers={}
        def getcode(self):return self.status
        def __enter__(self):return self
        def __exit__(self,*_):pass
        def read(self,*_):pytest.fail('read full archive body')
    result=m.catalog({'access':{'maximum_central_directory_bytes':32768}},{},tmp_path/'catalog',lambda *_args,**_kwargs:Response())
    assert not result['complete'] and len(result['requests'])==1
    assert (tmp_path/'catalog/00_eocd.bin').read_bytes()==b''
    assert json.loads((tmp_path/'catalog/result.json').read_text())['terminal_error'].startswith('RangeError:')


def test_directory_size_limit_precedes_second_request(tmp_path,monkeypatch):
    monkeypatch.setattr(m,'BASE',tmp_path)
    raw=struct.pack('<4s4H2LH',b'PK\x05\x06',0,0,1,1,40000,m.SIZE-22-40000,0);calls=[]
    def bounded(*args,**kwargs):
        calls.append(1);return {'status':206,'expected_bytes':22},raw
    monkeypatch.setattr(m.archive,'bounded_range',bounded)
    result=m.catalog({'access':{'maximum_central_directory_bytes':32768}},{},tmp_path/'catalog')
    assert not result['complete'] and len(calls)==1 and 'directory cap' in result['terminal_error']


def test_draft_refused_before_snapshot_or_network(monkeypatch):
    monkeypatch.setattr(m,'repository_state',lambda _:('synthetic',''))
    monkeypatch.setattr(m,'committed_bytes',lambda *_:b'schema: autorole.casas.source-metadata.v1\nstatus: draft\n')
    with pytest.raises(ValueError,match='unfrozen'):m.load_config()


def test_output_cannot_target_a_member_stage(tmp_path,monkeypatch):
    monkeypatch.setattr(m,'BASE',tmp_path)
    with pytest.raises(ValueError,match='fixed catalog'):m.catalog({}, {},tmp_path/'aruba_values')


@pytest.mark.parametrize('corruption',[None,'companion_license','archive_checksum','snapshot_sha'])
def test_both_rights_and_archive_identity_are_required(tmp_path,monkeypatch,corruption):
    cfg=yaml.safe_load(m.CONFIG.read_bytes()); snapshot=tmp_path/'outputs/p1r_activity/casas_metadata_v1';snapshot.mkdir(parents=True)
    for name,rid in [('labeled_record',17180309),('companion_record',15708568)]:
        api={'id':rid,'metadata':{'license':{'id':'cc-by-4.0'},'access_right':'open'}}
        if rid==17180309:
            api['files']=[{'key':'new_labeled_data.zip','size':m.SIZE,'checksum':'md5:86954063e1d2099d288f59227b19a749','links':{'self':m.URL}}]
            if corruption=='archive_checksum':api['files'][0]['checksum']='md5:wrong'
        elif corruption=='companion_license':api['metadata']['license']['id']='restricted'
        body=json.dumps(api).encode();path=snapshot/f'{rid}.json';path.write_bytes(body)
        cfg['source'][name].update(api_path=str(path.relative_to(tmp_path)),api_sha256=m.sha(body))
    if corruption=='snapshot_sha':cfg['source']['labeled_record']['api_sha256']='wrong'
    raw=yaml.safe_dump(cfg).encode();monkeypatch.setattr(m,'ROOT',tmp_path);monkeypatch.setattr(m,'BASE',snapshot)
    monkeypatch.setattr(m,'repository_state',lambda _:('synthetic',''))
    monkeypatch.setattr(m,'committed_bytes',lambda path,*_:raw if path.suffix=='.yaml' else b'synthetic_module')
    if corruption:
        with pytest.raises(ValueError,match='rights|declaration|SHA'):m.load_config(tmp_path/'configs/task.yaml')
    else:
        loaded,provenance=m.load_config(tmp_path/'configs/task.yaml')
        assert loaded['status']=='frozen_metadata_only' and len(provenance['input_bindings'])==2
