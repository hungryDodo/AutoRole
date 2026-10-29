"""Bounded, read-only source-member selection and decoding for pinned ZIP spans."""
from __future__ import annotations
import hashlib
from pathlib import PurePosixPath
import zlib
from autorole.data import widar_headers

_EXT={'.m','.c','.h','.py','.txt','.md'}
_BANNED={'.dat','.mat','.npz','.npy','.bin','.so','.dll','.exe','.pyc'}
def _require(ok,message):
    if not ok:raise ValueError(message)
def _allowed(name):
    if not isinstance(name,str) or not name or '\\' in name or '\0' in name or ':' in name:return False
    path=PurePosixPath(name);parts=path.parts;base=path.name;low=base.lower()
    if path.is_absolute():return False
    if any(part.startswith('.') or part.lower()=='__macosx' for part in parts):return False
    if PurePosixPath(base).suffix.lower() in _BANNED:return False
    if not path.suffix and any(low==p or low.startswith(p+'-') or low.startswith(p+'_') for p in ('readme','license','copying')):return True
    return PurePosixPath(base).suffix.lower() in _EXT

def select_sources(rows,names,directory_offset):
    """Select exact source rows and attach their immutable local-span boundary."""
    _require(isinstance(names,list) and 0<len(names)<=6 and len(names)==len(set(names)),'source name roster')
    _require(type(directory_offset) is int and directory_offset>0,'directory offset')
    catalog=list(rows);by={row.get('name'):row for row in catalog}
    _require(len(by)==len(catalog),'duplicate catalog names')
    ordered=sorted(catalog,key=lambda row:row['local_offset'])
    nexts={row['name']:(ordered[i+1]['local_offset'] if i+1<len(ordered) else directory_offset) for i,row in enumerate(ordered)}
    selected=[]
    for name in names:
        _require(isinstance(name,str) and name in by and _allowed(name),'whitelisted source member')
        row=dict(by[name]);nxt=nexts[name]
        _require(row['method'] in (0,8) and not(row['flags']&0x41) and 0<row['compressed_size']<=524288 and 0<row['uncompressed_size']<=524288,'bounded unencrypted source')
        _require(row['local_offset']<nxt<=directory_offset and nxt-row['local_offset']<=1048576,'source local span')
        row['next_local_offset']=nxt;selected.append(row)
    return selected

def _text(raw,allow_formfeed=False):
    for encoding in (('utf-8-sig','gb18030') if raw.startswith(b'\xef\xbb\xbf') else ('utf-8','gb18030')):
        try:text=raw.decode(encoding)
        except UnicodeDecodeError:continue
        if text.encode(encoding)==raw:break
    else:raise ValueError('source text encoding')
    formatting='\t\n\r\f' if allow_formfeed else '\t\n\r'
    if '\0' in text or any(ord(c)<32 and c not in formatting for c in text):raise ValueError('source text control')
    return text,encoding

def decode_source_member(envelope,entry):
    """Validate one exact local span, then return a fully bounded text payload."""
    envelope=bytes(envelope)
    _require(0<len(envelope)<=1048576 and all(type(entry.get(k)) is int and 0<entry[k]<=524288 for k in ('compressed_size','uncompressed_size')),'bounded source cap')
    _require(entry.get('next_local_offset',0)-entry.get('local_offset',0)==len(envelope),'exact local envelope')
    _require(_allowed(entry.get('name','')) and entry.get('method') in (0,8),'source entry')
    header=widar_headers.local_header_length(envelope[:30]);widar_headers.validate_local(envelope[:header],entry)
    payload_start=widar_headers.selected_payload_start(entry,header,entry['next_local_offset'])-entry['local_offset'];end=payload_start+entry['compressed_size']
    _require(0<=payload_start<=end<=len(envelope),'compressed bounds');compressed=envelope[payload_start:end]
    if entry['method']==0:raw=compressed;_require(len(raw)==entry['uncompressed_size'],'stored source size')
    else:
        decoder=zlib.decompressobj(-zlib.MAX_WBITS);raw=decoder.decompress(compressed,entry['uncompressed_size']+1)
        _require(decoder.eof and not decoder.unconsumed_tail and not decoder.unused_data and len(raw)==entry['uncompressed_size'],'full DEFLATE source')
    _require(zlib.crc32(raw)&0xffffffff==entry['crc32'],'source CRC')
    license_name=PurePosixPath(entry['name']).name.lower().split('.')[0] in ('copying','license')
    text,encoding=_text(raw,allow_formfeed=license_name)
    return {'raw':raw,'text':text,'encoding':encoding,'compressed_sha256':hashlib.sha256(compressed).hexdigest(),'header_bytes':header}
