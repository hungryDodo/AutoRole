import io
import zipfile
import pytest
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/data'))
from autorole.data import widar_headers
from autorole.data.widar_source_archive import decode_source_member,select_sources


def archive(method=zipfile.ZIP_DEFLATED,extra=True):
    stream=io.BytesIO()
    with zipfile.ZipFile(stream,'w',method) as z:
        z.writestr('README.txt',b'hello\n')
        z.writestr('get_doppler_spectrum.m',b'function y=x; end\n')
        if extra:z.writestr('user1-1-1-1-1-r1.dat',b'not source')
    raw=stream.getvalue();loc=widar_headers.find_eocd(raw,0,len(raw));rows=widar_headers.parse_directory(raw[loc['offset']:loc['offset']+loc['size']],loc,len(raw))
    return raw,rows,loc['offset']


@pytest.mark.parametrize('method',[zipfile.ZIP_STORED,zipfile.ZIP_DEFLATED])
def test_select_and_decode_exact_bounded_source_member(method):
    raw,rows,offset=archive(method);selected=select_sources(rows,['README.txt','get_doppler_spectrum.m'],offset)
    assert [x['name'] for x in selected]==['README.txt','get_doppler_spectrum.m']
    entry=selected[1];value=decode_source_member(raw[entry['local_offset']:entry['next_local_offset']],entry)
    assert value['text']=='function y=x; end\n' and value['raw']==b'function y=x; end\n'


def test_selector_rejects_missing_duplicate_unsafe_and_non_source_requests():
    raw,rows,offset=archive()
    for names in (['missing.m'],['README.txt','README.txt'],['../evil.m'],['user1-1-1-1-1-r1.dat'],['weights.npz'],['model.pyc']):
        with pytest.raises(ValueError):select_sources(rows,names,offset)


def test_selector_freezes_cap_and_excludes_hidden_or_macosx_paths():
    raw,rows,offset=archive();rows=rows+[dict(rows[0],name='__MACOSX/x.txt'),dict(rows[0],name='.hidden.py')]
    with pytest.raises(ValueError):select_sources(rows,['__MACOSX/x.txt'],offset)
    with pytest.raises(ValueError):select_sources(rows,['README.txt']*7,offset)


def test_decode_rejects_crc_truncation_extra_compressed_and_changed_local_name():
    raw,rows,offset=archive();entry=select_sources(rows,['README.txt'],offset)[0];envelope=raw[entry['local_offset']:entry['next_local_offset']]
    bad=dict(entry,crc32=entry['crc32']^1)
    with pytest.raises(ValueError):decode_source_member(envelope,bad)
    with pytest.raises(ValueError):decode_source_member(envelope[:-1],entry)
    with pytest.raises(ValueError):decode_source_member(envelope+b'extra',entry)
    changed=bytearray(envelope);changed[30:30+len('README.txt')]=b'CHANGED.md'
    with pytest.raises(ValueError):decode_source_member(bytes(changed),entry)


def test_decode_rejects_nul_and_nontext_encoding():
    for payload in (b'a\0b',b'\x81'):
        raw,rows,offset=single('README.txt',payload)
        entry=select_sources(rows,['README.txt'],offset)[0]
        with pytest.raises(ValueError,match='text'):decode_source_member(raw[:offset],entry)


def single(name,payload):
    stream=io.BytesIO()
    with zipfile.ZipFile(stream,'w',zipfile.ZIP_DEFLATED) as z:z.writestr(name,payload)
    raw=stream.getvalue();loc=widar_headers.find_eocd(raw,0,len(raw))
    rows=widar_headers.parse_directory(raw[loc['offset']:loc['offset']+loc['size']],loc,len(raw))
    return raw,rows,loc['offset']


@pytest.mark.parametrize('encoding',['utf-8','utf-8-sig','gb18030'])
def test_text_encoding_is_lossless_and_utf8_is_not_misidentified(encoding):
    text='function y=x; % 中文\n';raw,rows,end=single('get_doppler_spectrum.m',text.encode(encoding))
    entry=select_sources(rows,['get_doppler_spectrum.m'],end)[0]
    decoded=decode_source_member(raw[:end],entry)
    assert decoded['text']==text and decoded['encoding']==encoding


def test_source_labels_do_not_admit_csv_arrays_or_unsafe_present_catalog_rows():
    raw,rows,end=single('README.csv',b'1,2,3\n')
    with pytest.raises(ValueError):select_sources(rows,['README.csv'],end)
    for name in ('/evil.m','dir\\evil.m','../evil.m'):
        fake=[dict(rows[0],name=name)]
        with pytest.raises(ValueError):select_sources(fake,[name],end)


def test_decoder_enforces_cap_even_when_called_without_selector():
    raw,rows,end=single('README.txt',b'hello')
    entry=select_sources(rows,['README.txt'],end)[0]
    with pytest.raises(ValueError,match='cap|bounded'):
        decode_source_member(raw[:end],dict(entry,uncompressed_size=524289))


def test_sparse_reader_accepts_containment_but_rejects_gaps_and_conflicts():
    from replay_widar_source_audit import RetainedArchive
    reader=RetainedArchive(20,[(10,b'abcdefghij'),(12,b'cde'),(0,b'012')])
    reader.seek(10);assert reader.read(10)==b'abcdefghij'
    reader.seek(2)
    with pytest.raises(ValueError,match='unretained'):reader.read(9)
    with pytest.raises(ValueError,match='mismatch'):RetainedArchive(20,[(10,b'abcde'),(12,b'XX')])


def test_independent_zip_verification_cannot_open_a_data_member():
    from replay_widar_source_audit import verify_archive
    raw,rows,end=archive()
    with pytest.raises(ValueError,match='source|text'):
        verify_archive(len(raw),[(0,raw)],rows,{'user1-1-1-1-1-r1.dat':b'not source'})


def test_independent_sparse_zip_validates_text_without_the_large_data_gap():
    from replay_widar_source_audit import verify_archive
    stream=io.BytesIO();text=b'function y=x; end\n'
    with zipfile.ZipFile(stream,'w',zipfile.ZIP_STORED) as z:
        z.writestr('get_doppler_spectrum.m',text);z.writestr('example.mat',b'x'*100000)
    raw=stream.getvalue();loc=widar_headers.find_eocd(raw,0,len(raw))
    rows=widar_headers.parse_directory(raw[loc['offset']:loc['offset']+loc['size']],loc,len(raw))
    entry=select_sources(rows,['get_doppler_spectrum.m'],loc['offset'])[0]
    report=verify_archive(len(raw),[(0,raw[:entry['next_local_offset']]),(len(raw)-65558,raw[-65558:])],rows,{'get_doppler_spectrum.m':text})
    assert all(report['flags'].values()) and report['retained_bytes']<len(raw)


def test_crc_and_deflate_tail_fail_after_valid_local_header():
    import struct
    raw,rows,end=single('README.txt',b'hello\n');entry=select_sources(rows,['README.txt'],end)[0]
    envelope=bytearray(raw[:end]);envelope[-1]^=1
    with pytest.raises(ValueError):decode_source_member(bytes(envelope),entry)
    envelope=bytearray(raw[:end])+b'x';entry=dict(entry,compressed_size=entry['compressed_size']+1,next_local_offset=end+1)
    struct.pack_into('<I',envelope,18,entry['compressed_size'])
    with pytest.raises(ValueError,match='DEFLATE'):decode_source_member(bytes(envelope),entry)


def test_license_pagebreak_is_text_but_source_controls_and_nul_stay_rejected():
    for name,payload,accepted in [('COPYING',b'license\fpage\n',True),('get_doppler_spectrum.m',b'x\fy',False),
                                   ('LICENSE',b'x\0y',False),('COPYING',b'x\x07y',False)]:
        raw,rows,end=single(name,payload);entry=select_sources(rows,[name],end)[0]
        if accepted:assert decode_source_member(raw[:end],entry)['raw']==payload
        else:
            with pytest.raises(ValueError,match='text control'):decode_source_member(raw[:end],entry)
