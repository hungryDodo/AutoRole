"""Exact HF byte ranges with counted redirects and retained partial bodies."""
from __future__ import annotations

import hashlib
from pathlib import Path
import time
import urllib.error
import urllib.parse
import urllib.request


def hf_range_to_file(opener,url:str,begin:int,end:int,total:int,path:Path,*,allow_whole_file_response:bool=False)->dict:
    """No overflow probe, redirect body draining, retry, or full-GET fallback.

    The caller pins the repository revision, file identity and exact byte range.
    Partial bodies remain on disk on short reads or transfer failures.
    """
    expected=end-begin+1
    if not (0<=begin<=end<total and expected<=8<<20):raise ValueError('range budget')
    if allow_whole_file_response and (begin!=0 or end!=total-1):raise ValueError('whole-file permission requires complete range')
    if path.exists() or path.is_symlink():raise FileExistsError(path)
    started=time.monotonic();headers_deadline=started+15;body_deadline=started+16
    info={'url':url,'range':f'bytes={begin}-{end}','expected_bytes':expected,'hops':[],
          'size_bytes':0,'status':None,'body_cap_bytes':expected,'maximum_requests':3}
    original=url
    try:
        for _ in range(3):
            parts=urllib.parse.urlsplit(url);host=parts.hostname or ''
            if parts.scheme!='https' or parts.username or parts.password or not (host=='huggingface.co' or host.endswith(('.hf.co','.huggingface.co'))):
                raise ValueError('provider host or HTTPS boundary')
            remaining=headers_deadline-time.monotonic()
            if remaining<=0:raise TimeoutError('header sequence deadline')
            hop={'request_url_sha256':hashlib.sha256(url.encode()).hexdigest(),
                 'url_without_query':urllib.parse.urlunsplit((parts.scheme,parts.netloc,parts.path,'',''))}
            info['hops'].append(hop)
            request=urllib.request.Request(url,headers={'Range':info['range'],'Accept-Encoding':'identity'})
            try:response=opener(request,timeout=min(8,remaining))
            except urllib.error.HTTPError as error:
                hop['status']=error.code;location=error.headers.get('Location') if error.headers else None
                error.close()
                if error.code in (301,302,303,307,308) and location:
                    hop['redirect_location_sha256']=hashlib.sha256(location.encode()).hexdigest()
                    url=urllib.parse.urljoin(url,location);continue
                info['status']=error.code;raise ValueError('HTTP error; body unread') from None
            break
        else:raise ValueError('request count exhausted')
        with response:
            info['status']=getattr(response,'status',None);hop['status']=info['status']
            fields={key.lower():value for key,value in response.headers.items()}
            info.update(content_range=fields.get('content-range'),content_length=fields.get('content-length'),
                        content_encoding=fields.get('content-encoding'))
            status_ok=(info['status']==206 and info['content_range']==f'bytes {begin}-{end}/{total}') or (allow_whole_file_response and info['status']==200 and info['content_range'] is None)
            if (not status_ok
                or info['content_length']!=str(expected) or info['content_encoding'] not in (None,'','identity')):
                raise ValueError('response identity rejected before body')
            read=getattr(response,'read1',response.read);digest=hashlib.sha256()
            with path.open('xb') as target:
                while info['size_bytes']<expected:
                    if time.monotonic()>=body_deadline:raise TimeoutError('body deadline')
                    requested=min(65536,expected-info['size_bytes'])
                    block=read(requested)
                    if not block:raise ValueError('short body')
                    if len(block)>requested:raise ValueError('reader violated byte cap')
                    target.write(block);digest.update(block);info['size_bytes']+=len(block)
            info.update(sha256=digest.hexdigest(),complete=True)
    except Exception as error:
        info.update(complete=False,error_type=type(error).__name__,error=str(error) if isinstance(error,(ValueError,TimeoutError)) else 'transfer failed')
        if path.exists():info.update(size_bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    info.update(elapsed_seconds=time.monotonic()-started,url=original)
    return info
