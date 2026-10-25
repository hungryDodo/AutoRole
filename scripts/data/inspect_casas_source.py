#!/usr/bin/env python3
"""CASAS rights and ZIP directory only: never requests a member body."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import resource
import sys
import time
import urllib.request

import yaml
import audit_sensorscope_metadata as archive
from audit_sensorscope_deployment import output_guard

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from autorole.utils.provenance import committed_bytes, repository_state, file_evidence

CONFIG=ROOT/'configs/tasks/casas_source_metadata_v1.yaml'
BASE=ROOT/'outputs/p1r_activity/casas_metadata_v1'
URL='https://zenodo.org/api/records/17180309/files/new_labeled_data.zip/content'
SIZE=33021523
SOURCES=('scripts/data/inspect_casas_source.py','scripts/data/audit_sensorscope_metadata.py',
         'scripts/data/audit_sensorscope_deployment.py','src/autorole/utils/provenance.py')


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def load_config(path=CONFIG):
    head,dirty=repository_state(ROOT); raw=committed_bytes(path,ROOT,head); cfg=yaml.safe_load(raw)
    if cfg.get('schema')!='autorole.casas.source-metadata.v1' or cfg.get('status')!='frozen_metadata_only':
        raise ValueError('unfrozen metadata-only protocol')
    source=cfg['source']; access=cfg['access']
    if (source['archive_url'],source['archive_size_bytes'],source['archive_key'],source['provider_md5_declared_only'])!=(URL,SIZE,'new_labeled_data.zip','86954063e1d2099d288f59227b19a749'):
        raise ValueError('fixed archive identity')
    if access['maximum_requests']!=2 or access['maximum_central_directory_bytes']!=32768 or access['local_headers_member_bodies_sensor_values_and_activity_labels']!='closed':
        raise ValueError('metadata access boundary')
    bindings=[]
    for name,expected in [('labeled_record',17180309),('companion_record',15708568)]:
        binding=source[name]; p=ROOT/binding['api_path']
        if binding['id']!=expected or not p.resolve().is_relative_to(BASE) or p.is_symlink() or any(q.is_symlink() for q in p.parents):
            raise ValueError('metadata snapshot path/ID')
        body=p.read_bytes()
        if len(body)>256<<10 or sha(body)!=binding['api_sha256']: raise ValueError('metadata snapshot SHA')
        api=json.loads(body)
        if api['id']!=expected or api['metadata']['license']['id']!='cc-by-4.0' or api['metadata']['access_right']!='open':
            raise ValueError('source rights not qualified')
        if name=='labeled_record':
            selected=[f for f in api['files'] if f['key']==source['archive_key']]
            if len(selected)!=1 or selected[0]['size']!=SIZE or selected[0]['checksum']!='md5:'+source['provider_md5_declared_only'] or selected[0]['links']['self']!=URL:
                raise ValueError('provider archive declaration')
        bindings.append(file_evidence(p,purpose='provider_rights_metadata'))
    return cfg,{'commit':head,'git_status':dirty.splitlines(),'config':str(path.relative_to(ROOT)),
                'config_sha256':sha(raw),'module_sha256':{n:sha(committed_bytes(ROOT/n,ROOT,head)) for n in SOURCES},
                'input_bindings':bindings,'argv':sys.argv,'python':sys.version,'pyyaml':yaml.__version__}


def catalog(cfg,provenance,output,opener=urllib.request.urlopen):
    output=output.absolute()
    if output.parent!=BASE or output.name not in ('catalog','catalog_recovery1'): raise ValueError('fixed catalog output')
    output=output_guard(output); output.mkdir(parents=True,exist_ok=False); start=time.monotonic()
    report={'schema':'autorole.casas.source-catalog.v1','complete':False,'provenance':provenance,
            'member_bodies_requested':False,'sensor_or_label_values_decoded':False,'native_task_admitted':False,
            'whole_archive_md5_verified':False,'requests':[]}
    def get(label,begin,end,cap):
        sequence=len(report['requests'])
        if sequence>=2: raise ValueError('request budget')
        try: info,body=archive.bounded_range(opener,URL,begin,end,SIZE,cap,timeout=8)
        except archive.RangeError as error:
            archive.retain(output,sequence,label,error.info,error.body);report['requests'].append(error.info);raise
        archive.retain(output,sequence,label,info,body);report['requests'].append(info)
        if info.get('status')!=206: raise ValueError('range response failed without reading full body')
        return body
    try:
        archive.establish_resources();report['resources']=archive.resource_gate()
        eocd=archive.parse_eocd(get('eocd',SIZE-22,SIZE-1,22),SIZE)
        if eocd['size']>cfg['access']['maximum_central_directory_bytes']: raise ValueError('central-directory cap')
        entries=archive.parse_central(get('directory',eocd['offset'],eocd['offset']+eocd['size']-1,32768),eocd)
        if len({e['name'] for e in entries})!=len(entries): raise ValueError('ambiguous duplicate filenames')
        if any(e['flags']&1 or e['method'] not in (0,8) or e['local_offset']>=eocd['offset'] for e in entries):
            raise ValueError('unsupported directory entry')
        report.update(complete=True,eocd=eocd,entries=entries,total_body_bytes=sum(r.get('expected_bytes',0) for r in report['requests']))
    except Exception as error: report['terminal_error']=f'{type(error).__name__}: {error}'
    report.update(elapsed_seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  external_process_timeout_seconds=25,artifacts=[file_evidence(p,purpose='zip_directory_range') for p in sorted(output.iterdir()) if p.is_file()])
    if report['elapsed_seconds']>25: report.update(complete=False,terminal_error='StageBudgetExceeded')
    raw=(json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    if len(raw)+sum(p.stat().st_size for p in output.iterdir() if p.is_file())>8<<20: raise ValueError('output cap')
    archive.exclusive(output/'result.json',raw)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=BASE/'catalog');args=p.parse_args()
    cfg,provenance=load_config();result=catalog(cfg,provenance,args.output)
    print(json.dumps({k:result.get(k) for k in ('complete','total_body_bytes','terminal_error')}));return 0 if result['complete'] else 1


if __name__=='__main__':raise SystemExit(main())
