#!/usr/bin/env python3
"""Characterize an acoustic delay proxy without inferring a physical clock."""
from __future__ import annotations
import hashlib,json,resource,subprocess,sys,time
from itertools import combinations
from pathlib import Path
import numpy as np
import yaml
import inspect_dipco_headers as headers
from autorole.data.acoustic_delay import gcc_phat
from autorole.utils.provenance import committed_bytes,file_evidence,repository_state

ROOT=headers.ROOT;CONFIG=ROOT/'configs/tasks/dipco_acoustic_proxy_v1.yaml';BASE=ROOT/'outputs/p1r_activity/dipco_acoustic_proxy_v1'
MODULES=(*headers.MODULES,'src/autorole/data/acoustic_delay.py','scripts/data/audit_dipco_acoustic_proxy.py')
NODES=('U01','U02','U03')


def require(value,message):
    if not value:raise ValueError(message)


def authenticate_reports(inputs):
    """Authenticate pinned report graphs, including raw bytes, before array reads."""
    verified={};seen=set();reports={}
    def bind(item):
        path=Path(item['path']);path=path if path.is_absolute() else ROOT/path
        require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(ROOT),'safe cached evidence path')
        identity=(item['size_bytes'],item['sha256'])
        if str(path) not in verified:
            require(path.stat().st_size==identity[0] and hashlib.sha256(path.read_bytes()).hexdigest()==identity[1],'cached evidence identity')
            verified[str(path)]=file_evidence(path,purpose='authenticated_existing_source')
        else:require((verified[str(path)]['size_bytes'],verified[str(path)]['sha256'])==identity,'consistent cached evidence identity')
        return path
    def walk(path):
        if path in seen:return
        seen.add(path);report=json.loads(path.read_bytes())
        for item in report.get('input_bindings',[])+report.get('artifacts',[]):
            child=bind(item)
            if child.name=='result.json' and (ROOT/'outputs') in child.resolve().parents:walk(child)
    for key,item in inputs.items():
        path=ROOT/item['path'];bind(dict(item,size_bytes=path.stat().st_size));report=json.loads(path.read_bytes())
        require(report.get('complete') is True,'complete pinned parent report')
        walk(path);prov=report.get('provenance',{})
        if 'module_sha256' in prov:
            require(len(prov['commit'])==40,'full historical producer commit')
            if 'config' in prov:
                payload=subprocess.check_output(['git','show',f"{prov['commit']}:{prov['config']}"],cwd=ROOT)
                require(hashlib.sha256(payload).hexdigest()==prov['config_sha256'],'historical config pin')
            for module,digest in prov['module_sha256'].items():
                payload=subprocess.check_output(['git','show',f"{prov['commit']}:{module}"],cwd=ROOT)
                require(hashlib.sha256(payload).hexdigest()==digest,'historical producer module pin')
        reports[key]=report
    return reports,list(verified.values())


def delayed_control(seed,delay,gain,snr_db,condition):
    """Delay the shared source before cropping; no circular-shift artifacts."""
    rng=np.random.default_rng([seed,delay+5000,condition]);source=rng.normal(size=48000)
    left=source[16000:32000].copy();right=source[16000-delay:32000-delay].copy()
    if snr_db is not None:
        left+=rng.normal(size=16000)*np.sqrt(np.mean(left*left))*10**(-snr_db/20)
        right+=rng.normal(size=16000)*np.sqrt(np.mean(right*right))*10**(-snr_db/20)
    return left,gain*right


def controls(cfg):
    options={key:cfg['estimator'][key] for key in ('sample_rate','nfft','lo_hz','hi_hz','max_delay_ms','guard_ms','floor_relative','mad_floor','psr_min','peak_ratio_min')}
    rows=[];correct=[];null_reliable=0;spec=cfg['controls']
    for si,seed in enumerate(spec['seeds']):
        gain=spec['gains_by_seed'][si]
        for delay in spec['delays_samples']:
            for ci,snr in enumerate(spec['snr_db']):
                left,right=delayed_control(seed,delay,gain,snr,ci);result=gcc_phat(left,right,**options)
                tolerance=spec['positive_tolerance_samples_noiseless' if snr is None else 'positive_tolerance_samples_noisy']
                success=bool(result['valid'] and result['heuristic_reliable'] and abs(result['delay_samples']-delay)<=tolerance)
                rows.append({'kind':'synthetic_known_delay','seed':seed,'gain':gain,'snr_db':snr,'expected_delay_samples':delay,
                             'tolerance_samples':tolerance,'success':success,'estimate':result});correct.append(success)
                rng=np.random.default_rng([seed,delay+5000,ci,903]);a=rng.normal(size=16000);b=gain*rng.normal(size=16000)
                null=gcc_phat(a,b,**options);null_reliable+=int(null['heuristic_reliable'])
                rows.append({'kind':'independent_synthetic_null','seed':seed,'gain':gain,'matching_condition_snr_db':snr,'cell_delay_id':delay,'estimate':null})
    passed=bool(all(correct) and null_reliable<=spec['maximum_reliable_synthetic_nulls'])
    return options,rows,{'positive_cases':len(correct),'positive_successes':sum(correct),'synthetic_null_cases':len(correct),
                         'synthetic_null_reliable':null_reliable,'controls_passed':passed}


def cached_pcm(bindings):
    known={b['path'] for b in bindings};x=np.empty((360,16000,3),dtype=np.int16)
    for start,relative in ((0,'outputs/p1r_activity/dipco_signal_prefix_v1'),(180,'outputs/p1r_activity/dipco_fit_extension_v1')):
        for node,name in enumerate(NODES):
            path=ROOT/relative/name/'pcm.bin';require(str(path) in known and path.stat().st_size==5760000,'all fixed PCM paths authenticated before read')
    for start,relative in ((0,'outputs/p1r_activity/dipco_signal_prefix_v1'),(180,'outputs/p1r_activity/dipco_fit_extension_v1')):
        for node,name in enumerate(NODES):x[start:start+180,:,node]=np.fromfile(ROOT/relative/name/'pcm.bin',dtype='<i2').reshape(180,16000)
    return x


def summarize(rows,reference_ms,minimum_difference):
    summaries={}
    for segment in range(2):
        for i,j in combinations(range(3),2):
            pair=f'ch{i}_ch{j}';groups={};flags={}
            for kind in ('native_corresponding','temporally_mismatched'):
                selected=[r for r in rows if r['kind']==kind and r['segment']==segment and r['pair']==pair]
                require(len(selected)==180,'every native and mismatched window retained')
                valid=[r for r in selected if r['estimate']['valid']];reliable=[r for r in selected if r['estimate']['heuristic_reliable']]
                delays=[r['estimate']['delay_ms'] for r in reliable];flags[kind]={r['window_second'] for r in reliable}
                groups[kind]={'windows':180,'valid':len(valid),'ambiguous_or_invalid':180-len(reliable),'heuristic_reliable':len(reliable),
                              'reliable_fraction':len(reliable)/180,'median_abs_reliable_delay_ms':float(np.median(np.abs(delays))) if delays else None,
                              'min_reliable_delay_ms':min(delays) if delays else None,'max_reliable_delay_ms':max(delays) if delays else None,
                              'reliable_outside_direct_path_reference':sum(abs(d)>reference_ms for d in delays)}
            native=flags['native_corresponding'];mismatch=flags['temporally_mismatched'];difference=(len(native)-len(mismatch))/180
            summaries[f'segment{segment}_{pair}']={'groups':groups,'native_minus_mismatch_reliable_fraction':difference,
                'paired_reliability_counts':{'both':len(native&mismatch),'native_only':len(native-mismatch),'mismatch_only':len(mismatch-native),'neither':180-len(native|mismatch)},
                'proxy_discrimination_prediction_met':difference>=minimum_difference}
    return summaries


def main():
    head,dirty=repository_state(ROOT);raw=committed_bytes(CONFIG,ROOT,head);cfg=yaml.safe_load(raw)
    require(cfg['schema']=='autorole.dipco.acoustic-proxy.v1' and cfg['status']=='frozen_proxy_characterization_not_clock_admission','frozen acoustic proxy protocol')
    out=headers.metadata.output_guard(BASE/'audit');out.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    report={'schema':'autorole.dipco.acoustic-proxy-result.v1','complete':False,'native_values_computed':False,'source_GETs':0,
            'clock_ground_truth_or_old_gate_pass_claim':False,'primary_sources':cfg['primary_sources'],
            'provenance':{'commit':head,'git_status':dirty.splitlines(),'config':str(CONFIG.relative_to(ROOT)),'config_sha256':hashlib.sha256(raw).hexdigest(),
                          'argv':sys.argv,'python':sys.version,'numpy':np.__version__,
                          'module_sha256':{p:hashlib.sha256(committed_bytes(ROOT/p,ROOT,head)).hexdigest() for p in MODULES}}}
    try:
        headers.metadata.archive.establish_resources();report['resources']=headers.metadata.archive.resource_gate()
        parents,bindings=authenticate_reports(cfg['source']['reports']);report['input_bindings']=bindings
        require(parents['tail_audit']['gate']['coarse_source_consistency_eligible'] is False,'old failed gate preserved')
        options,rows,control_report=controls(cfg);report['controls']=control_report
        if control_report['controls_passed']:
            x=cached_pcm(bindings);report['native_values_computed']=True
            reference_ms=1000*float(np.linalg.norm(cfg['native']['reference_room_dimensions_m']))/cfg['native']['reference_speed_lower_assumption_m_per_s']+1000/options['sample_rate']
            for second in range(360):
                mismatch=(second//180)*180+(second%180+60)%180
                for i,j in combinations(range(3),2):
                    for kind,right_second in (('native_corresponding',second),('temporally_mismatched',mismatch)):
                        estimate=gcc_phat(x[second,:,i],x[right_second,:,j],**options)
                        rows.append({'kind':kind,'segment':second//180,'window_second':second,'right_window_second':right_second,
                                     'pair':f'ch{i}_ch{j}','estimate':estimate})
            summary=summarize(rows,reference_ms,cfg['native']['native_discrimination_minimum_fraction_difference'])
            report.update(native_summary=summary,direct_path_reference_ms=reference_ms,
                          uniform_proxy_discrimination_prediction_met=all(s['proxy_discrimination_prediction_met'] for s in summary.values()))
        else:report['native_not_run_reason']='Frozen synthetic control criterion failed; no native GCC values inspected'
        observations=''.join(json.dumps(row,sort_keys=True,allow_nan=False)+'\n' for row in rows).encode()
        headers.metadata.archive.exclusive(out/'observations.jsonl',observations)
        report.update(complete=True,observation_rows=len(rows),original_599_joint_gate=False,
                      interpretation='Acoustic proxy diagnosis only. Neither peak side of the direct-path reference identifies physical clock offset or source identity.')
    except Exception as error:report['terminal_error']=f'{type(error).__name__}: {error}'
    report.update(elapsed_seconds=time.monotonic()-started,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,external_process_timeout_seconds=25,
                  artifacts=[file_evidence(p,purpose='acoustic_proxy_controls_and_observations') for p in sorted(out.iterdir()) if p.is_file()])
    if report['elapsed_seconds']>25:report.update(complete=False,terminal_error='StageBudgetExceeded')
    body=(json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    require(len(body)+sum(p.stat().st_size for p in out.iterdir() if p.is_file())<=8<<20,'stage output cap')
    headers.metadata.archive.exclusive(out/'result.json',body);print(json.dumps({k:report.get(k) for k in ('complete','native_values_computed','uniform_proxy_discrimination_prediction_met','terminal_error')}))
    return 0 if report['complete'] else 1


if __name__=='__main__':raise SystemExit(main())
