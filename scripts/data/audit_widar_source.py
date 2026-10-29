#!/usr/bin/env python3
"""Read-only bounded author-code audit; numerical/example members stay opaque."""
from __future__ import annotations
import argparse,hashlib,json,re,urllib.parse
from pathlib import Path
import yaml
import audit_widar_headers as http
from autorole.data import widar_headers as codec
from autorole.utils.provenance import committed_bytes,file_evidence,repository_state,verify_file_evidence,write_exclusive_json

ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'outputs/p1r_activity/widar_dfs_source_audit_v1'
CONFIG=ROOT/'configs/tasks/widar_dfs_source_audit_v1.yaml';SELECTION=ROOT/'configs/tasks/widar_dfs_source_selection_v1.yaml'
http.BASE=BASE
def req(ok,message):
    if not ok:raise ValueError(message)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def ev(p,purpose):return file_evidence(Path(p),purpose=purpose)

def config():
    head,_=repository_state(ROOT);cfg=yaml.safe_load(committed_bytes(CONFIG,ROOT,head))
    req(cfg['schema']=='autorole.widar-dfs-source-audit.v1','source-audit schema')
    for path,key in [('result','sha256'),('boundary','boundary_sha256')]:
        req(sha(ROOT/cfg['parent'][path])==cfg['parent'][key],'pinned parent '+path)
    req(sha(ROOT/cfg['source']['metadata'])==cfg['source']['metadata_sha256'],'source metadata SHA')
    with (ROOT/'EXPERIMENT_INDEX.jsonl').open('rb') as f:
        for line in f:
            row=json.loads(line)
            if row['id']==cfg['parent']['id']:
                req(hashlib.sha256(line).hexdigest()==cfg['parent']['index_row_sha256_including_LF'],'parent index line with LF');break
        else:raise ValueError('missing parent index row')
    return cfg

def request(cfg,label,url,**kwargs):
    return http.fetch(label,url,max_requests=cfg['resources']['maximum_network_requests'],
        total_cap=cfg['resources']['maximum_network_body_bytes'],**kwargs)

def archive(cfg):
    rows=load(ROOT/cfg['source']['metadata'])['dirent_list']
    selected=[r for r in rows if r.get('file_path')==cfg['source']['archive_path']]
    req(len(selected)==1 and not selected[0]['is_dir'] and selected[0]['size']==cfg['source']['archive_size_bytes'],'exact author-code archive metadata')
    path=cfg['source']['archive_path'];url=http.HOST+f'/d/{http.TOKEN}/files/?p='+urllib.parse.quote(path,safe='')+'&dl=1'
    info,_=request(cfg,'archive_link',url,cap=65536,redirect=True,redirect_suffix='/DFSExtractionCode.zip')
    target=info.get('redirect_location','');p=urllib.parse.urlsplit(target)
    req(info.get('status')==302 and p.scheme=='https' and p.hostname=='cloud.tsinghua.edu.cn' and p.path.endswith('/DFSExtractionCode.zip'),'samehost exact code archive redirect')
    head,_=request(cfg,'archive_HEAD',target,method='HEAD',cap=65536);h=head['headers']
    req(int(h.get('content-length',0))==cfg['source']['archive_size_bytes'],'archive size remains pinned')
    identity='etag' if h.get('etag') and not h['etag'].startswith('W/') else 'last-modified'
    req(bool(h.get(identity)),'archive stable response identity')
    return dict(url=target,size_bytes=cfg['source']['archive_size_bytes'],identity_header=identity,identity_value=h[identity],source_path=path)

def authenticated_archive(cfg):
    a=load(BASE/'archive/result.json');head=load(BASE/'http/archive_HEAD/result.json');link=load(BASE/'http/archive_link/result.json')
    req(a['complete'] and a['config']['sha256']==sha(CONFIG) and a['source_path']==cfg['source']['archive_path']
        and a['size_bytes']==cfg['source']['archive_size_bytes'] and head['complete'] and link['complete']
        and a['url']==head['url']==link['redirect_location']
        and a['identity_value']==head['headers'][a['identity_header']],'bound archive identity')
    return a

def catalog(cfg,out):
    a=authenticated_archive(cfg);total=a['size_bytes'];start=max(0,total-131072)
    _,tail=request(cfg,'archive_tail',a['url'],cap=131072,span=(start,total-1),archive=a)
    loc=codec.find_eocd(tail,start,total)
    if loc['zip64']:
        offset=loc['zip64_record_offset']
        if start<=offset and offset+56<=total:record=tail[offset-start:]
        else:_,record=request(cfg,'zip64_record',a['url'],cap=1024,span=(offset,min(offset+1023,total-1)),archive=a)
        loc=codec.resolve_zip64(record,offset,loc)
    req(loc['size']<=cfg['resources']['maximum_directory_bytes'],'bounded code directory')
    if start<=loc['offset'] and loc['offset']+loc['size']<=total:
        directory=tail[loc['offset']-start:loc['offset']-start+loc['size']];reused=True
    else:
        _,directory=request(cfg,'central_directory',a['url'],cap=cfg['resources']['maximum_directory_bytes'],
            span=(loc['offset'],loc['offset']+loc['size']-1),archive=a);reused=False
    entries=codec.parse_directory(directory,loc,total);(out/'central_directory.bin').write_bytes(directory)
    return dict(entries=entries,locator=loc,reused_tail_for_directory=reused,
        directory=ev(out/'central_directory.bin','code ZIP directory bytes'),metadata_only=True,no_source_or_numerical_members_interpreted=True)

def selected(cfg):
    from autorole.data.widar_source_archive import select_sources
    head,_=repository_state(ROOT);spec=yaml.safe_load(committed_bytes(SELECTION,ROOT,head))
    cat=load(BASE/'catalog/result.json')
    req(spec['schema']=='autorole.widar-dfs-source-selection.v1' and cat['complete'],'selection and complete metadata')
    req(spec['audit_config_sha256']==sha(CONFIG) and spec['catalog_sha256']==sha(BASE/'catalog/result.json'),'selection frozen after exact catalog')
    req(sum(Path(n).name==cfg['selection']['required_basename'] for n in spec['members'])==1,'required DFS source entry')
    verify_file_evidence(cat['directory']);a=authenticated_archive(cfg)
    rows=codec.parse_directory(Path(cat['directory']['path']).read_bytes(),cat['locator'],a['size_bytes'])
    req(rows==cat['entries'],'catalog reparse before any source request')
    return select_sources(rows,spec['members'],cat['locator']['offset'])

def member(cfg,index,out,cached=False):
    from autorole.data.widar_source_archive import decode_source_member
    entries=selected(cfg);req(type(index) is int and 0<=index<len(entries),'selected ordinal')
    entry=entries[index];a=authenticated_archive(cfg);start=entry['local_offset'];end=entry['next_local_offset']-1
    req(end-start+1<=cfg['resources']['maximum_member_envelope_bytes'],'source envelope cap')
    label=f'source_{index:02d}'
    if cached:
        prior=load(BASE/f'sources/{index:02d}/result.json');r=load(BASE/f'http/{label}/result.json')
        req(not prior['complete'] and prior.get('terminal_error')=='ValueError: source text control','specific text-format recovery only')
        req(r['complete'] and r['url']==a['url'] and r['headers'][a['identity_header']]==a['identity_value']
            and r['request_headers']['Range']==f'bytes={start}-{end}'
            and r['headers']['content-range']==f'bytes {start}-{end}/{a["size_bytes"]}','exact previously retained response')
        verify_file_evidence(r['body']);body=Path(r['body']['path']).read_bytes();req(len(body)==end-start+1,'cached envelope exact size')
    else:_,body=request(cfg,label,a['url'],cap=cfg['resources']['maximum_member_envelope_bytes'],span=(start,end),archive=a)
    decoded=decode_source_member(body,entry)
    (out/'source.bin').write_bytes(decoded['raw']);(out/'source.txt').write_bytes(decoded['text'].encode('utf-8'))
    return dict(entry=entry,source_ordinal=index,source_raw=ev(out/'source.bin','full CRC-checked original source bytes'),
        source_text=ev(out/'source.txt','decoded source for static inspection only'),encoding=decoded['encoding'],
        compressed_sha256=decoded['compressed_sha256'],header_bytes=decoded['header_bytes'],
        complete_EOF_size_CRC=True,source_lines=len(decoded['text'].splitlines()),source_executed=False,cached_text_recovery=cached,
        selection=ev(SELECTION,'frozen exact source member whitelist'),response=ev(BASE/f'http/{label}/result.json','range and archive identity'))

def source_result_path(index):
    path=BASE/f'sources/{index:02d}/result.json';r=load(path)
    if r['complete']:return path
    req(r.get('terminal_error')=='ValueError: source text control','only preserved text-format failure has cached recovery')
    return path.parent/'recovery_v2/result.json'

def collect(cfg):
    entries=selected(cfg);members=[];bindings=[]
    for i,entry in enumerate(entries):
        path=source_result_path(i);r=load(path)
        req(r['complete'] and r['config']['sha256']==sha(CONFIG) and r['entry']==entry and r['source_ordinal']==i
            and r['complete_EOF_size_CRC'] and not r['source_executed'] and r['selection']['sha256']==sha(SELECTION),'every exact selected source complete')
        verify_file_evidence(r['source_raw']);verify_file_evidence(r['source_text']);members.append(r);bindings.append(ev(path,'selected source result'))
    return dict(members=members,input_bindings=bindings,source_selection=ev(SELECTION,'frozen text-only selector'),
        no_source_execution_or_numerical_members=True,source_members=len(members))

def proof(cfg):
    from replay_widar_source_audit import verify_archive
    a=authenticated_archive(cfg);manifest=load(BASE/'prepare/result.json');cat=load(BASE/'catalog/result.json')
    req(manifest['complete'] and manifest['source_selection']['sha256']==sha(SELECTION),'complete selected sources')
    segments=[]
    for p in sorted((BASE/'http').glob('*/result.json')):
        r=load(p);span=r.get('request_headers',{}).get('Range')
        if not span:continue
        req(r['complete'] and r['headers'][a['identity_header']]==a['identity_value'],'range proof identity')
        match=re.fullmatch(r'bytes=(\d+)-(\d+)',span);req(match is not None,'range form')
        lo,hi=map(int,match.groups());verify_file_evidence(r['body']);body=Path(r['body']['path']).read_bytes()
        req(len(body)==hi-lo+1,'range body length');segments.append((lo,body))
    raw={}
    for m in manifest['members']:
        verify_file_evidence(m['source_raw']);raw[m['entry']['name']]=Path(m['source_raw']['path']).read_bytes()
    report=verify_archive(a['size_bytes'],segments,cat['entries'],raw)
    return dict(verification=report,all_directory_metadata_and_selected_source_bytes_exact=True,
        unretained_reads_fail=True,no_network_or_unselected_numeric_decode=True,
        input_bindings=[ev(BASE/'catalog/result.json','primary catalog'),ev(BASE/'prepare/result.json','selected complete text sources')])

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('stage',choices=('archive','catalog','member','collect','proof'))
    ap.add_argument('index',type=int,nargs='?');ap.add_argument('--recover-cached',action='store_true');args=ap.parse_args();cfg=config()
    req(not args.recover_cached or args.stage=='member','cached recovery is source-member only')
    name=f'sources/{args.index:02d}' if args.stage=='member' else {'collect':'prepare','proof':'replay'}.get(args.stage,args.stage)
    if args.recover_cached:name+='/recovery_v2'
    out=BASE/name;out.mkdir(parents=True,exist_ok=False);head,dirty=repository_state(ROOT)
    result=dict(schema='autorole.widar-source-audit.v1',stage=args.stage,complete=False,
        config=ev(CONFIG,'committed source-only audit'),provenance=dict(commit=head,git_status=dirty.splitlines()))
    try:
        value=member(cfg,args.index,out,cached=args.recover_cached) if args.stage=='member' else catalog(cfg,out) if args.stage=='catalog' else {'archive':archive,'collect':collect,'proof':proof}[args.stage](cfg)
        result.update(value,complete=True)
    except Exception as error:result['terminal_error']=type(error).__name__+': '+str(error)
    req(len(json.dumps(result))+sum(p.stat().st_size for p in out.rglob('*') if p.is_file())<=8<<20,'derived stage cap')
    write_exclusive_json(out/'result.json',result)
    print(json.dumps({k:result.get(k) for k in ('complete','stage','source_members','source_lines','terminal_error')}));return 0 if result['complete'] else 1
if __name__=='__main__':raise SystemExit(main())
