#!/usr/bin/env python3
"""One frozen DiPCo WAV header, without decoding any waveform samples."""
from __future__ import annotations

import argparse
import json
import resource
import struct
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

import yaml
import inspect_casas_source as metadata
from autorole.utils.provenance import committed_bytes, file_evidence, repository_state

ROOT=metadata.ROOT
CONFIG=ROOT/'configs/tasks/dipco_headers_v1.yaml'
BASE=ROOT/'outputs/p1r_activity/dipco_headers_v1'
MODULES=('scripts/data/inspect_dipco_headers.py',*metadata.SOURCES)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        return None


def exact_header_range(opener,url,total):
    """Never probe a 45th byte: it would be the first PCM byte in this task."""
    original=url;hops=[];deadline=time.monotonic()+15
    for _ in range(3):
        parsed=urllib.parse.urlsplit(url);host=parsed.hostname or ''
        if parsed.scheme!='https' or parsed.username or parsed.password or not (host=='huggingface.co' or host.endswith(('.hf.co','.huggingface.co'))):
            return {'url':original,'hops':hops,'status':None,'error':'Redirect host/scheme rejected without request'},b''
        remaining=deadline-time.monotonic()
        if remaining<=0:return {'url':original,'hops':hops,'status':None,'error':'Request sequence deadline'},b''
        request=urllib.request.Request(url,headers={'Range':'bytes=0-43','Accept-Encoding':'identity'})
        hop={'url_without_query':urllib.parse.urlunsplit((parsed.scheme,parsed.netloc,parsed.path,'','')),
             'request_url_sha256':metadata.sha(url.encode())}
        hops.append(hop)
        try:response=opener(request,timeout=min(8,remaining))
        except urllib.error.HTTPError as error:
            hop['status']=error.code
            location=error.headers.get('Location') if error.headers else None
            error.close()  # Never drain a redirect/error body.
            if error.code in (301,302,303,307,308) and location:
                hop['redirect_location_sha256']=metadata.sha(location.encode());url=urllib.parse.urljoin(url,location)
                continue
            return {'url':original,'hops':hops,'status':error.code,'error':'HTTPError; body deliberately unread'},b''
        break
    else:return {'url':original,'hops':hops,'status':None,'error':'Three request limit; no final response'},b''
    with response:
        status=getattr(response,'status',None);headers=response.headers
        hop['status']=status
        info={'url':original,'hops':hops,'status':status,'range':'bytes=0-43','expected_bytes':44,
              'content_range':metadata.archive.header(headers,'Content-Range'),
              'content_length':metadata.archive.header(headers,'Content-Length'),
              'content_encoding':metadata.archive.header(headers,'Content-Encoding')}
        if (status!=206 or info['content_range']!=f'bytes 0-43/{total}' or info['content_length']!='44'
            or info['content_encoding'] not in (None,'','identity')):
            info['error']='Header identity rejected before body read'
            return info,b''
        raw=response.read(44)
        info.update(size_bytes=len(raw),sha256=metadata.sha(raw))
        if len(raw)!=44:raise metadata.archive.RangeError('Short header body',info,raw)
        return info,raw


def parse_header(raw,total):
    if len(raw)!=44:raise ValueError('exactly44 header bytes required')
    riff,size,wave,fmt,fmt_size,pcm,channels,rate,byte_rate,align,bits,data,nbytes=struct.unpack('<4sI4s4sIHHIIHH4sI',raw)
    if (riff,wave,fmt,fmt_size,pcm,channels,rate,byte_rate,align,bits,data)!=(b'RIFF',b'WAVE',b'fmt ',16,1,1,16000,32000,2,16,b'data'):
        raise ValueError('canonical mono16kHz signed16PCM header required; no adaptive wider read')
    if size+8!=total or nbytes+44!=total or nbytes%align:raise ValueError('WAV length conservation')
    return {'sample_rate_hz':rate,'channels':channels,'sample_bits':bits,'sample_frames':nbytes//align,
            'duration_seconds':nbytes/byte_rate,'data_offset_bytes':44,'data_size_bytes':nbytes,
            'waveform_samples_decoded':False,'full_file_sha256_verified':False}


def load(node):
    head,dirty=repository_state(ROOT);raw=committed_bytes(CONFIG,ROOT,head);cfg=yaml.safe_load(raw)
    if cfg['schema']!='autorole.dipco.headers.v1' or cfg['status']!='frozen_header_only_no_waveform_samples_or_fine_transcriptions':
        raise ValueError('frozen header scope required')
    source=cfg['source'];bindings=[]
    for key,sha_key in [('API','API'),('license','license'),('manifest','manifest'),('mirror_license','license')]:
        p=ROOT/source[f'{key}_path'];body=p.read_bytes()
        if len(body)>256<<10 or metadata.sha(body)!=source[f'{sha_key}_sha256']:raise ValueError('retained metadata identity')
        bindings.append(file_evidence(p,purpose='source_rights_or_manifest'))
    api=json.loads((ROOT/source['API_path']).read_bytes())
    if api['id']!=8122551 or api['metadata']['license']['id']!='cdla-permissive-1.0' or api['metadata']['access_right']!='open':
        raise ValueError('source license/record identity')
    if source['repository']!='huckiyang/DiPCo' or source['repository_commit']!='e2b29d3d0d88692c744feb15e290f7316b68014e':raise ValueError('frozen mirror')
    entry=source['files'][node]
    if node not in ('U01','U02','U03') or entry['path']!=f'audio/dev/S02_{node}.CH1.wav' or entry['size_bytes']!=57618044:
        raise ValueError('exact S02 header roster')
    manifest=json.loads((ROOT/source['manifest_path']).read_bytes())
    matches=[f for f in manifest if f['path']==entry['path']]
    if len(matches)!=1 or matches[0]['size']!=entry['size_bytes'] or matches[0]['lfs']['oid']!=entry['declared_full_file_sha256_not_verified']:
        raise ValueError('file/LFS declaration')
    if cfg['access']['maximum_body_bytes']!=44 or cfg['access']['maximum_requests_per_stage']!=3:raise ValueError('access cap')
    prov={'commit':head,'git_status':dirty.splitlines(),'config':str(CONFIG.relative_to(ROOT)),'config_sha256':metadata.sha(raw),
          'module_sha256':{p:metadata.sha(committed_bytes(ROOT/p,ROOT,head)) for p in MODULES},'argv':sys.argv}
    return cfg,entry,prov,bindings


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--node',choices=('U01','U02','U03'),required=True);args=p.parse_args()
    cfg,entry,provenance,bindings=load(args.node);out=metadata.output_guard(BASE/args.node);out.mkdir(parents=True,exist_ok=False)
    start=time.monotonic();report={'schema':'autorole.dipco.header-result.v1','complete':False,'node':args.node,'provenance':provenance,
                                'input_bindings':bindings,'entry':entry,'fine_transcriptions_or_waveform_samples_decoded':False}
    try:
        metadata.archive.establish_resources();report['resources']=metadata.archive.resource_gate()
        s=cfg['source'];url=f"https://huggingface.co/datasets/{s['repository']}/resolve/{s['repository_commit']}/{entry['path']}"
        opener=urllib.request.build_opener(NoRedirect()).open
        try:info,raw=exact_header_range(opener,url,entry['size_bytes'])
        except metadata.archive.RangeError as error:
            metadata.archive.retain(out,0,'header',error.info,error.body);report['request']=error.info;raise
        metadata.archive.retain(out,0,'header',info,raw);report['request']=info
        if info['status']!=206 or info.get('error'):raise ValueError('exact range failed without full-body fallback')
        report.update(header=parse_header(raw,entry['size_bytes']),complete=True)
    except Exception as error:report['terminal_error']=f'{type(error).__name__}: {error}'
    report.update(elapsed_seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  external_process_timeout_seconds=25,artifacts=[file_evidence(p,purpose='header_only_HTTP') for p in sorted(out.iterdir()) if p.is_file()])
    if report['elapsed_seconds']>25:report.update(complete=False,terminal_error='StageBudgetExceeded')
    encoded=(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()
    if len(encoded)+sum(p.stat().st_size for p in out.iterdir() if p.is_file())>8<<20:raise ValueError('output cap')
    metadata.archive.exclusive(out/'result.json',encoded)
    print(json.dumps({k:report.get(k) for k in ('complete','node','header','terminal_error')}))
    return 0 if report['complete'] else 1


if __name__=='__main__':raise SystemExit(main())
