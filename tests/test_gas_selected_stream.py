"""Generated ZIP authorization, lifecycle and explicit source-completion checks."""
from copy import deepcopy
from datetime import date, timedelta
import hashlib
import json
import struct
import warnings
import zipfile

import pytest

from autorole.data.gas_catalogue import day_assignment
from autorole.data.gas_selected_stream import SelectedGasMemberBins


def _seal(selected):
    return dict(schema='autorole.gas-metadata-selection.v1',complete=True,selected=selected,
                selection_sha256=hashlib.sha256(json.dumps(selected,sort_keys=True,separators=(',',':')).encode()).hexdigest())


def _name(split):
    day=date(2020,1,1)
    while day_assignment(day.strftime('%Y%m%d'))!=split:day+=timedelta(days=1)
    return f'WTD_upload/CO_100/L4/{day:%Y%m%d}1200_board_setPoint_500V_fan_setPoint_060_mfc_setPoint_CO_100ppm_p7'


def _row(ms):
    fields=[str(ms)]+['0']*10
    for _ in range(9):fields.extend(['1']+['100']*8)
    return (' '.join(fields)+'\n').encode()


@pytest.fixture(scope='module')
def payload():
    return b''.join(_row(second*1000+sample*1000//90)for second in range(80)for sample in range(90))+_row(80000)+_row(80010)


def _fixture(tmp_path,payload,*,method=zipfile.ZIP_STORED,split='FIT',suffix='',duplicate=False):
    path=tmp_path/'generated.zip';name=_name(split)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',UserWarning)
        with zipfile.ZipFile(path,'w',compression=method)as archive:
            archive.writestr(name+suffix,payload)
            if duplicate:archive.writestr(name+suffix,payload)
            info=archive.getinfo(name+suffix)
    row=dict(name=name,split=split,compressed_size=info.compress_size,uncompressed_size=info.file_size,crc32=info.CRC)
    selection=_seal({s:[row]if s==split else[]for s in('FIT','DEVELOPMENT','CONFIRMATION')})
    return path,selection,name,hashlib.sha256(payload).hexdigest()


def _source(args,**kwargs):
    path,selection,name,sha=args
    return SelectedGasMemberBins(path,selection,name,expected_width=kwargs.pop('expected_width',92),expected_sha256=kwargs.pop('expected_sha256',sha),**kwargs)


@pytest.mark.parametrize('method',[zipfile.ZIP_STORED,zipfile.ZIP_DEFLATED])
def test_normal_bin_exhaustion_keeps_member_open_for_explicit_finish(tmp_path,payload,method):
    source=_source(_fixture(tmp_path,payload,method=method))
    with source:
        assert len(list(source))==80
        prefix=source.record()
        assert not prefix['closed'] and not prefix['member_rows_and_identity_complete']
        assert prefix['source']['rows_emitted']==7200 and prefix['source']['rows_read']==7201
        assert prefix['source']['pending_boundary']['second']==80
        complete=source.finish_member_admission()
        assert complete['member_rows_and_identity_complete'] and complete['source']['eof_observed']
        assert complete['source']['rows_read']==7202 and complete['source']['rows_drained']==2
        assert source.finish_member_admission()==complete
        assert not complete['native_admission'] and not complete['new_deployment_costs_admitted']
    assert source.record()['closed'] and source._member.closed and source._archive.fp is None


def test_early_close_does_not_drain_or_admit_and_rejects_reentry(tmp_path,payload):
    source=_source(_fixture(tmp_path,payload))
    with pytest.raises(ValueError):next(source)
    with pytest.raises(ValueError):source.finish_member_admission()
    with source:
        for _ in range(20):next(source)
        before=source.record()['source']
    after=source.record()
    assert after['source']==before and before['rows_read']==1801
    assert after['closed'] and not after['member_rows_and_identity_complete']
    assert source._member.closed and source._archive.fp is None
    for operation in (source.__enter__,source.__next__,source.finish_member_admission):
        with pytest.raises(ValueError):operation()


@pytest.mark.parametrize('kind',['CONFIRMATION','unselected','digest','duplicate','width','sha','oversize'])
def test_invalid_authorization_or_bounds_stop_before_archive_open(tmp_path,payload,monkeypatch,kind):
    args=list(_fixture(tmp_path,payload,split='CONFIRMATION'if kind=='CONFIRMATION'else'FIT'))
    kwargs={}
    if kind=='unselected':args[2]=args[2]+'unselected'
    elif kind=='digest':args[1]['selection_sha256']='0'*64
    elif kind=='duplicate':
        args[1]['selected']['CONFIRMATION'].append(deepcopy(args[1]['selected']['FIT'][0]));args[1]=_seal(args[1]['selected'])
    elif kind=='width':kwargs['expected_width']=True
    elif kind=='sha':kwargs['expected_sha256']='ABC'
    elif kind=='oversize':args[1]['selected']['FIT'][0]['uncompressed_size']=(16<<20)+1;args[1]=_seal(args[1]['selected'])
    monkeypatch.setattr(zipfile,'ZipFile',lambda *a,**k:pytest.fail('archive was opened'))
    with pytest.raises(ValueError):
        with _source(args,**kwargs):pass


@pytest.mark.parametrize('field',['compressed_size','uncompressed_size','crc32'])
def test_identity_mismatch_rejects_before_body_and_closes_failed_enter(tmp_path,payload,monkeypatch,field):
    args=list(_fixture(tmp_path,payload));args[1]['selected']['FIT'][0][field]+=1;args[1]=_seal(args[1]['selected'])
    original=zipfile.ZipFile;handles=[]
    def tracking(*a,**k):
        archive=original(*a,**k);handles.append(archive);return archive
    monkeypatch.setattr(zipfile,'ZipFile',tracking)
    monkeypatch.setattr(original,'open',lambda *a,**k:pytest.fail('member body was opened'))
    source=_source(args)
    with pytest.raises(ValueError):source.__enter__()
    assert handles and all(archive.fp is None for archive in handles)
    assert source.record()['closed'] and not source.record()['member_rows_and_identity_complete']


@pytest.mark.parametrize('kind',['duplicate','nul_original','encryption','strong_encryption','patched_data','masked_headers','reserved_flags','method'])
def test_ambiguous_or_unsupported_zip_identity_never_opens_body(tmp_path,payload,monkeypatch,kind):
    args=_fixture(tmp_path,payload,duplicate=kind=='duplicate',suffix='Xjunk'if kind=='nul_original'else'')
    path,_,name,_=args;data=bytearray(path.read_bytes())
    if kind=='nul_original':data=data.replace((name+'Xjunk').encode(),name.encode()+b'\0junk')
    elif kind not in('duplicate','nul_original'):
        local=data.index(b'PK\x03\x04');central=data.index(b'PK\x01\x02')
        flag={'encryption':1,'strong_encryption':1<<6,'patched_data':1<<5,'masked_headers':1<<13,'reserved_flags':1<<15}
        for offset in((local+8,central+10)if kind=='method'else(local+6,central+8)):
            struct.pack_into('<H',data,offset,zipfile.ZIP_BZIP2 if kind=='method'else flag[kind])
    path.write_bytes(data)
    monkeypatch.setattr(zipfile.ZipFile,'open',lambda *a,**k:pytest.fail('member body was opened'))
    source=_source(args)
    with pytest.raises(ValueError):source.__enter__()
    assert source.record()['closed'] and source._archive.fp is None


@pytest.mark.parametrize('kind',['crc','sha','tail','long_line','truncated_archive'])
def test_corrupt_or_incomplete_sources_never_complete_and_cleanup(tmp_path,payload,kind):
    if kind=='tail':payload=payload.rsplit(b'100',1)[0]+b'NaN\n'
    elif kind=='long_line':payload=b' '*8193+b'\n'+payload
    args=list(_fixture(tmp_path,payload));path=args[0]
    if kind=='crc':
        data=bytearray(path.read_bytes());crc=args[1]['selected']['FIT'][0]['crc32']^1
        struct.pack_into('<I',data,data.index(b'PK\x03\x04')+14,crc)
        struct.pack_into('<I',data,data.index(b'PK\x01\x02')+16,crc);path.write_bytes(data)
        args[1]['selected']['FIT'][0]['crc32']=crc;args[1]=_seal(args[1]['selected'])
    elif kind=='sha':args[3]='0'*64
    elif kind=='truncated_archive':path.write_bytes(path.read_bytes()[:-22])
    source=_source(args)
    with pytest.raises((ValueError,zipfile.BadZipFile,EOFError)):
        with source:source.finish_member_admission()
    assert source.record()['closed'] and not source.record()['member_rows_and_identity_complete']
    assert not source.record()['native_admission']
    if source._archive is not None:assert source._archive.fp is None
    if source._member is not None:assert source._member.closed


def test_selection_and_record_snapshots_are_immutable_to_caller(tmp_path,payload):
    args=_fixture(tmp_path,payload,split='DEVELOPMENT');source=_source(args);before=source.record()
    args[1]['selected']['DEVELOPMENT'][0]['crc32']^=1
    before['selected_member']['crc32']^=2
    with source:
        assert source.record()['selected_member']['crc32']!=args[1]['selected']['DEVELOPMENT'][0]['crc32']
        complete=source.finish_member_admission()
        assert complete['member_rows_and_identity_complete'] and complete['selection_sha256']==args[1]['selection_sha256']
