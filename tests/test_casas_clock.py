from datetime import date, timedelta
from io import BytesIO
from pathlib import Path
import struct
import sys
import zlib

import pytest
import yaml

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/data'))
import collect_casas_clock as m


def line(day,sensor='M001',time='12:00:00',suffix=b'ON hidden_activity'):
    return f'{day} {time} {sensor} '.encode()+suffix+b'\n'


def test_sparse_prefix_date_gate_precedes_suffix_decode():
    raw=line('2020-01-01')+line('2020-01-01','M002')+b''.join(line(f'2020-01-0{i}',suffix=b'\xff\xfe_CLOSED') for i in range(2,5))
    r=m.clock_metadata(raw,['M001','M002'],2,1)
    assert len(r['first_date_schema_preview'])==2
    assert all('2020-01-01' in p['text'] for p in r['first_date_schema_preview'])
    assert r['selected']=={'fit_dates':['2020-01-02','2020-01-03'],'development_dates':['2020-01-04']}
    # No per-node motion requirement: quiet M002 stays in the fixed roster.
    assert r['metadata_window_eligible'] and 'M002' not in r['daily_metadata']['2020-01-02']['sensor_rows']


def test_preview_permanently_stops_when_date_changes_even_if_clock_returns():
    raw=line('2020-01-01')+line('2020-01-02',suffix=b'\xff_CLOSED')+line('2020-01-01',time='13:00:00',suffix=b'\xff_CLOSED')
    r=m.clock_metadata(raw,['M001'],1,1)
    assert len(r['first_date_schema_preview'])==1 and r['backsteps']==1
    assert r['ambiguous_calendar_dates']==['2020-01-01','2020-01-02']


def test_preview_is_bounded_to_first_eight_first_date_records():
    raw=b''.join(line('2020-01-01',time=f'12:00:{i:02d}',suffix=b'ON first_day') for i in range(8))
    raw+=line('2020-01-01',time='12:01:00',suffix=b'\xff_CLOSED')
    r=m.clock_metadata(raw,['M001'],1,1)
    assert len(r['first_date_schema_preview'])==8 and r['metadata_rows']==9


def test_same_stamp_other_nodes_allowed_same_sensor_duplicate_excluded():
    raw=line('2020-01-01')+line('2020-01-01','M002')
    raw+=line('2020-01-02')+line('2020-01-02')
    for i in range(3,6):raw+=line(f'2020-01-0{i}')
    r=m.clock_metadata(raw,['M001','M002'],2,1)
    assert r['same_sensor_duplicates_in_stamp_group']==1 and r['ambiguous_calendar_dates']==['2020-01-02']
    assert r['selected']['fit_dates']==['2020-01-03','2020-01-04']


def test_backstep_dates_excluded_without_sorting_and_roster_mismatch_not_reselected():
    raw=line('2020-01-01')+line('2020-01-02',time='13:00:00')+line('2020-01-02',time='12:00:00')
    raw+=b''.join(line(f'2020-01-0{i}') for i in range(3,6))
    r=m.clock_metadata(raw,['M001'],2,1)
    assert r['backsteps']==1 and r['selected']['development_dates']==['2020-01-05']
    wrong=m.clock_metadata(raw,['M001','M002'],2,1)
    assert not wrong['expected_PIR_roster_matches'] and wrong['selected'] is None


def test_raw_member_crc_size_eof_before_any_metadata_parsing():
    raw=line('2020-01-01');z=zlib.compressobj(wbits=-15);compressed=z.compress(raw)+z.flush()
    entry={'compressed_size':len(compressed),'uncompressed_size':len(raw),'crc32':zlib.crc32(raw)&0xffffffff}
    assert m.decode_member(compressed,entry)==raw
    for changed in [dict(entry,crc32=0),dict(entry,uncompressed_size=len(raw)+1),dict(entry,uncompressed_size=m.MAX_RAW+1)]:
        with pytest.raises(ValueError,match='cap|CRC'):m.decode_member(compressed,changed)
    with pytest.raises(ValueError,match='coverage'):m.decode_member(compressed[:-1],entry)
    with pytest.raises(ValueError,match='boundary'):m.decode_member(compressed+b'extra',dict(entry,compressed_size=len(compressed)+5))


@pytest.fixture
def source_fixture(tmp_path,monkeypatch):
    root=tmp_path;folder=root/'outputs/casas';monkeypatch.setattr(m,'ROOT',root);monkeypatch.setattr(m,'BASE',folder)
    monkeypatch.setattr(m.metadata,'output_guard',lambda p:p)
    monkeypatch.setattr(m.metadata.archive,'establish_resources',lambda:None)
    monkeypatch.setattr(m.metadata.archive,'resource_gate',lambda:{'synthetic':True})
    cfg=yaml.safe_load(m.CONFIG.read_bytes())
    e=cfg['source']['member'];name=e['name'].encode()
    header=struct.pack('<4s5H3L2H',b'PK\x03\x04',20,e['flags'],e['method'],0,0,e['crc32'],e['compressed_size'],e['uncompressed_size'],len(name),28)+name+bytes(28)
    calls=[]
    class Response(BytesIO):
        status=206
        def getcode(self):return self.status
    def opener(request,timeout):
        begin,end=map(int,request.headers['Range'].removeprefix('bytes=').split('-'));calls.append((begin,end))
        assert end<67,'header request reached body'
        r=Response(header[begin:end+1]);r.headers={'Content-Range':f'bytes {begin}-{end}/{m.metadata.SIZE}','Content-Length':str(end-begin+1)};return r
    return cfg,{'commit':'synthetic','config_sha256':'synthetic','module_sha256':{}},opener,calls,header


def test_header_authentication_and_retained_tamper_stop_before_collection(source_fixture):
    cfg,prov,opener,calls,_=source_fixture
    r=m.run(cfg,prov,'header',opener=opener)
    assert r['complete'] and r['data_start']==67 and calls==[(0,29),(30,66)]
    assert m.header_cache(cfg,prov)[0]==67
    (m.BASE/'header/00_lfh_fixed.bin').write_bytes(b'tampered')
    def forbidden(*_args,**_kwargs):pytest.fail('tampered header reached GET')
    failed=m.run(cfg,prov,'collect',batch=0,opener=forbidden)
    assert not failed['complete'] and 'SHA/size' in failed['terminal_error']


def test_header_cannot_shift_payload_into_next_home(source_fixture,monkeypatch):
    cfg,prov,_,calls,header=source_fixture
    changed=bytearray(header[:30]);struct.pack_into('<H',changed,28,29)
    def bounded(*args,**kwargs):
        calls.append(1);return {'status':206,'sha256':m.metadata.sha(bytes(changed))},bytes(changed)
    monkeypatch.setattr(m.metadata.archive,'bounded_range',bounded)
    r=m.run(cfg,prov,'header')
    assert not r['complete'] and 'member fence' in r['terminal_error'] and len(calls)==1


@pytest.mark.parametrize('batch',[-1,7,None])
def test_batch_boundaries_precede_network(source_fixture,batch):
    cfg,prov,_,_,_=source_fixture
    with pytest.raises(ValueError,match='boundary'):m.run(cfg,prov,'collect',batch=batch)
