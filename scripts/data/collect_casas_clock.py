#!/usr/bin/env python3
"""Authenticate one Aruba member, then inspect clocks and a first-date prefix only."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import json
import math
from pathlib import Path
import re
import resource
import struct
import sys
import time
import urllib.request
import zlib

import yaml
import inspect_casas_source as metadata
from autorole.utils.provenance import committed_bytes, file_evidence

ROOT=metadata.ROOT
CONFIG=ROOT/'configs/tasks/casas_aruba_clock_v1.yaml'
BASE=ROOT/'outputs/p1r_activity/casas_aruba_clock_v1'
PART=1<<20
MAX_RAW=64<<20
EXPECTED={'name':'aruba.txt','flags':0,'method':8,'crc32':3366747349,
          'compressed_size':13665539,'uncompressed_size':61119935,'local_offset':0}
MODULES=(*metadata.SOURCES,'scripts/data/collect_casas_clock.py')


def blob(path,expected_sha=None,size=None,cap=MAX_RAW):
    path=Path(path);path=path if path.is_absolute() else ROOT/path
    if not path.resolve().is_relative_to(ROOT/'outputs') or path.is_symlink() or any(p.is_symlink() for p in path.parents):
        raise ValueError('unsafe retained input')
    if path.stat().st_size>cap:raise ValueError('retained input cap')
    raw=path.read_bytes()
    if (expected_sha is not None and metadata.sha(raw)!=expected_sha) or (size is not None and len(raw)!=size):
        raise ValueError('retained SHA/size mismatch')
    return raw


def load_config():
    _,parent=metadata.load_config();head=parent['commit'];raw=committed_bytes(CONFIG,ROOT,head);cfg=yaml.safe_load(raw)
    if cfg.get('schema')!='autorole.casas.aruba-clock.v1' or cfg.get('status')!='frozen_clock_and_prefix_schema_only' or cfg['source']['member']!=EXPECTED:
        raise ValueError('unfrozen exact Aruba boundary')
    if cfg['limits']!={'maximum_raw_bytes':MAX_RAW,'maximum_line_bytes':8192,'request_timeout_seconds':8,'maximum_parts_per_batch':2,'header_requests':2,
                       'recovery':'atmost_one_new_output_recovery1_for_failed_stage_same_protocol_no_overwrite'}:
        raise ValueError('fixed source limits')
    if cfg['clock']['fit_days']!=14 or cfg['clock']['development_days']!=7 or cfg['clock']['expected_PIR_ids']!='M001_through_M031_exact_no_roster_reselection':
        raise ValueError('fixed roster/calendar split')
    if cfg['source']['metadata_config_sha256']!=parent['config_sha256']:
        raise ValueError('metadata protocol identity')
    catbind=cfg['source']['catalog'];proofbind=cfg['source']['independent_catalog']
    catalog=json.loads(blob(catbind['path'],catbind['sha256'],cap=1<<20))
    proof=json.loads(blob(proofbind['path'],proofbind['sha256'],cap=1<<20))
    if not catalog['complete'] or catalog['member_bodies_requested'] or proof.get('complete') is not True or proof['catalog_sha256']!=catbind['sha256'] or EXPECTED not in catalog['entries']:
        raise ValueError('parent catalog/proof identity')
    next_offset=min(e['local_offset'] for e in catalog['entries'] if e['local_offset']>EXPECTED['local_offset'])
    if cfg['source']['member_end_exclusive']!=next_offset or next_offset!=13665606:
        raise ValueError('next-member source fence')
    provenance={**parent,'config':str(CONFIG.relative_to(ROOT)),'config_sha256':metadata.sha(raw),
                'metadata_config_sha256':parent['config_sha256'],'module_sha256':{p:metadata.sha(committed_bytes(ROOT/p,ROOT,head)) for p in MODULES},
                'parent_catalog':catbind,'independent_catalog':proofbind,'argv':sys.argv}
    return cfg,provenance


def output_path(mode,batch=None,explicit=None):
    name='header' if mode=='header' else 'clock' if mode=='clock' else f'batch_{batch}'
    output=(explicit or BASE/name).absolute()
    if output.parent!=BASE or output.name not in (name,name+'_recovery1'):raise ValueError('fixed output stage')
    return metadata.output_guard(output)


def same_launch(a,b):
    return all(a.get(k)==b.get(k) for k in ('commit','config_sha256','module_sha256'))


def successful(name,provenance):
    completed=[]
    for suffix in ('','_recovery1'):
        folder=BASE/(name+suffix);p=folder/'result.json'
        if p.is_file():
            report=json.loads(blob(p,cap=1<<20))
            if report.get('complete'):completed.append((report,folder))
    if len(completed)!=1:raise ValueError('exactly one completed retained stage required')
    report,folder=completed[0]
    if report['stage']!=name or not same_launch(report['provenance'],provenance):raise ValueError('retained launch/stage mismatch')
    return report,folder


def retained_asset(report,folder,name,cap):
    assets=[a for a in report['artifacts'] if Path(a['path']).name==name]
    if len(assets)!=1:raise ValueError('one retained asset identity required')
    a=assets[0];recorded=Path(a['path']);recorded=recorded if recorded.is_absolute() else ROOT/recorded
    if recorded.absolute()!=folder/name:raise ValueError('asset path identity')
    return blob(folder/name,a['sha256'],a['size_bytes'],cap)


def retained_range(report,folder,label,begin,end,cap):
    matches=[(i,r) for i,r in enumerate(report['requests']) if r.get('label')==label]
    if len(matches)!=1:raise ValueError('one retained range required')
    i,info=matches[0];stem=f'{i:02d}_{label}'
    header=json.loads(retained_asset(report,folder,stem+'.http.json',8192))
    body=retained_asset(report,folder,stem+'.bin',cap)
    if header!=info or info['status']!=206 or info['url']!=metadata.URL or info['range']!=f'bytes={begin}-{end}' or info['content_range']!=f'bytes {begin}-{end}/{metadata.SIZE}' or len(body)!=end-begin+1 or info['sha256']!=metadata.sha(body):
        raise ValueError('retained HTTP/range/body identity')
    if info.get('content_length') is not None and int(info['content_length'])!=len(body):raise ValueError('retained Content-Length')
    if info.get('content_encoding') not in (None,'','identity'):raise ValueError('retained encoding')
    return body


def header_cache(cfg,provenance):
    report,folder=successful('header',provenance);entry=cfg['source']['member'];offset=entry['local_offset']
    fixed=retained_range(report,folder,'lfh_fixed',offset,offset+29,30)
    nlen,xlen=struct.unpack_from('<HH',fixed,26);length=30+nlen+xlen
    if length>8192 or offset+length+entry['compressed_size']>cfg['source']['member_end_exclusive']:raise ValueError('header/member fence')
    rest=retained_range(report,folder,'lfh_tail',offset+30,offset+length-1,8192)
    if metadata.archive.local_identity(fixed+rest,entry)!=length or report['data_start']!=offset+length:
        raise ValueError('authenticated member data offset')
    return report['data_start'],file_evidence(folder/'result.json',purpose='authenticated_member_header')


def get_range(output,report,label,begin,end,cap,opener):
    sequence=len(report['requests'])
    if sequence>=2:raise ValueError('per-stage request cap')
    try:info,body=metadata.archive.bounded_range(opener,metadata.URL,begin,end,metadata.SIZE,cap,timeout=8)
    except metadata.archive.RangeError as error:
        error.info['label']=label;metadata.archive.retain(output,sequence,label,error.info,error.body);report['requests'].append(error.info);raise
    info['label']=label;metadata.archive.retain(output,sequence,label,info,body);report['requests'].append(info)
    if info.get('status')!=206:raise ValueError('HTTP failure; no full body read')
    return body


def decode_member(compressed,entry):
    if not 0<entry['uncompressed_size']<=MAX_RAW or len(compressed)!=entry['compressed_size']:raise ValueError('member size cap/coverage')
    z=zlib.decompressobj(-15);raw=z.decompress(compressed,MAX_RAW+1)
    if len(raw)>MAX_RAW or not z.eof or z.unused_data or z.unconsumed_tail:raise ValueError('rawDEFLATE boundary')
    if len(raw)!=entry['uncompressed_size'] or zlib.crc32(raw)&0xffffffff!=entry['crc32']:raise ValueError('raw size/CRC before text')
    return raw


def clock_metadata(raw,expected_ids=None,fit_days=14,dev_days=7):
    """Caller authenticated all raw bytes. Never decode suffix after preview gate."""
    if not isinstance(raw,bytes) or len(raw)>MAX_RAW:raise ValueError('raw cap')
    expected=set((f'M{i:03d}' for i in range(1,32)) if expected_ids is None else expected_ids)
    daily={};ids=set();bad=set();preview=[];preview_closed=False;first=None;last=None
    previous=None;group_stamp=None;group_ids=set();backsteps=duplicates=rows=0
    for number,line in enumerate(raw.splitlines(),1):
        if not line.strip() or line.lstrip().startswith(b'#'):continue
        if len(line)>8192:raise ValueError('line cap')
        fields=line.split(maxsplit=3)
        if len(fields)!=4:raise ValueError('source date/time/sensor/message columns')
        if not re.fullmatch(rb'\d{4}-\d{2}-\d{2}',fields[0]) or not re.fullmatch(rb'\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?',fields[1]):
            raise ValueError('source calendar timestamp format')
        stamp=datetime.fromisoformat(fields[0].decode('ascii')+'T'+fields[1].decode('ascii'))
        sensor=fields[2].decode('ascii')
        if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]{0,31}',sensor):raise ValueError('sensor ID format')
        day=stamp.date().isoformat()
        if first is None:first=stamp
        if stamp.date()!=first.date():preview_closed=True
        if not preview_closed and len(preview)<8:
            preview.append({'source_line':number,'text':line.decode('utf-8'),'sha256':metadata.sha(line)})
        rows+=1;ids.add(sensor);item=daily.setdefault(day,{'rows':0,'sensor_rows':{}});item['rows']+=1
        item['sensor_rows'][sensor]=item['sensor_rows'].get(sensor,0)+1
        if previous is not None and stamp<previous:
            backsteps+=1;bad.update((previous.date().isoformat(),day))
        if stamp!=group_stamp:group_stamp=stamp;group_ids=set()
        if sensor in group_ids:duplicates+=1;bad.add(day)
        group_ids.add(sensor);previous=last=stamp
    if first is None:raise ValueError('empty source')
    motion={sensor for sensor in ids if sensor.startswith('M')};roster_ok=motion==expected
    selected=None;rejected=0;start=first.date()+timedelta(days=1);end=max(datetime.fromisoformat(d).date() for d in daily)
    while start+timedelta(days=fit_days+dev_days-1)<=end:
        window=[(start+timedelta(days=i)).isoformat() for i in range(fit_days+dev_days)]
        if roster_ok and all(d in daily and d not in bad for d in window):
            selected={'fit_dates':window[:fit_days],'development_dates':window[fit_days:]};break
        rejected+=1;start+=timedelta(days=1)
    return {'metadata_rows':rows,'first_source_timestamp':first.isoformat(),'last_source_timestamp_in_file':last.isoformat(),
            'source_sensor_ids':sorted(ids),'source_PIR_ids':sorted(motion),'expected_PIR_roster_matches':roster_ok,
            'daily_metadata':daily,'backsteps':backsteps,'same_sensor_duplicates_in_stamp_group':duplicates,'ambiguous_calendar_dates':sorted(bad),
            'first_date_schema_preview':preview,'preview_excluded_calendar_date':first.date().isoformat(),
            'preview_labels_are_consumed_only_on_excluded_first_date':True,'other_message_or_activity_text_decoded':False,
            'rejected_earlier_calendar_starts':rejected,'selected':selected,'metadata_window_eligible':selected is not None,
            'interpretation':'Source calendar/file-order development population only; no physical synchronization, availability, activity-label validity or inference admission.'}


def finish(output,report,start):
    report.update(elapsed_seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  external_process_timeout_seconds=25,artifacts=[file_evidence(p,purpose='Aruba_stage') for p in sorted(output.iterdir()) if p.is_file()])
    if report['elapsed_seconds']>25:report.update(complete=False,terminal_error='StageBudgetExceeded')
    raw=(json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    if len(raw)+sum(p.stat().st_size for p in output.iterdir() if p.is_file())>8<<20:raise ValueError('output cap')
    metadata.archive.exclusive(output/'result.json',raw)
    return report


def run(cfg,provenance,mode,batch=None,output=None,opener=urllib.request.urlopen):
    entry=cfg['source']['member'];part_count=math.ceil(entry['compressed_size']/PART);batch_count=math.ceil(part_count/2)
    if mode not in ('header','collect','clock') or (mode=='collect' and (batch is None or not 0<=batch<batch_count)) or (mode!='collect' and batch is not None):
        raise ValueError('stage/batch boundary')
    output=output_path(mode,batch,output);output.mkdir(parents=True,exist_ok=False);start=time.monotonic()
    report={'schema':'autorole.casas.aruba-clock-stage.v1','stage':'header' if mode=='header' else 'clock' if mode=='clock' else f'batch_{batch}',
            'complete':False,'provenance':provenance,'entry':entry,'requests':[],'other_homes_accessed':False,'native_task_admitted':False}
    try:
        metadata.archive.establish_resources();report['resources']=metadata.archive.resource_gate()
        if mode=='header':
            offset=entry['local_offset'];fixed=get_range(output,report,'lfh_fixed',offset,offset+29,30,opener)
            nlen,xlen=struct.unpack_from('<HH',fixed,26);length=30+nlen+xlen
            if length>8192 or length<=30 or offset+length+entry['compressed_size']>cfg['source']['member_end_exclusive']:raise ValueError('local header/name member fence')
            rest=get_range(output,report,'lfh_tail',offset+30,offset+length-1,8192,opener)
            metadata.archive.local_identity(fixed+rest,entry)
            report.update(data_start=offset+length,member_payload_read=False,complete=True)
        else:
            data_start,header_binding=header_cache(cfg,provenance)
            if data_start+entry['compressed_size']>cfg['source']['member_end_exclusive']:raise ValueError('member span crosses next home')
            report['input_bindings']=[header_binding]
            if mode=='collect':
                for part in range(2*batch,min(2*batch+2,part_count)):
                    begin=data_start+part*PART;end=min(begin+PART,data_start+entry['compressed_size'])-1
                    get_range(output,report,f'part_{part}',begin,end,PART,opener)
                report.update(complete=True,batch=batch,compressed_values_opaque=True)
            else:
                parts=[];bindings=[]
                for index in range(batch_count):
                    prior,folder=successful(f'batch_{index}',provenance)
                    for part in range(2*index,min(2*index+2,part_count)):
                        begin=data_start+part*PART;end=min(begin+PART,data_start+entry['compressed_size'])-1
                        parts.append(retained_range(prior,folder,f'part_{part}',begin,end,PART))
                    bindings.append(file_evidence(folder/'result.json',purpose='authenticated_compressed_parts'))
                compressed=b''.join(parts);raw=decode_member(compressed,entry)
                report.update(compressed_sha256=metadata.sha(compressed),raw_sha256=metadata.sha(raw),
                              whole_member_CRC_verified=True,raw_member_written_to_disk=False,
                              compressed_bytes=len(compressed),raw_bytes=len(raw))
                inspected=clock_metadata(raw)
                report.update(complete=True,clock=inspected,input_bindings=[header_binding,*bindings],
                              source_fields_decoded='Date/time/sensorID; atmost8full lines only on excluded first calendar date.')
    except Exception as error:report['terminal_error']=f'{type(error).__name__}: {error}'
    return finish(output,report,start)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('header','collect','clock'));p.add_argument('--batch',type=int);p.add_argument('--output',type=Path)
    a=p.parse_args();cfg,provenance=load_config();result=run(cfg,provenance,a.mode,a.batch,a.output)
    print(json.dumps({k:result.get(k) for k in ('complete','stage','compressed_bytes','raw_bytes','terminal_error')}))
    return 0 if result['complete'] else 1


if __name__=='__main__':raise SystemExit(main())
