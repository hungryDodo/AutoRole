#!/usr/bin/env python3
"""Cross existing action traces with delivery settings; diagnostics, not policies."""
from __future__ import annotations
import hashlib,itertools,json,resource,sys,time
from pathlib import Path
import numpy as np
import yaml
import audit_dipco_acoustic_proxy as sources
import evaluate_dipco_paid_timeline as parent
import run_dipco_base_pilot as scoring
from autorole.data.paid_counterfactual import replay_actions
from autorole.utils.provenance import committed_bytes,file_evidence,repository_state

ROOT=sources.ROOT;CONFIG=ROOT/'configs/tasks/dipco_crossed_delivery_v1.yaml'
BASE=ROOT/'outputs/p1r_activity/dipco_crossed_delivery_v1'
PARENT=ROOT/'outputs/p1r_activity/dipco_paid_timeline_v1'
MODULES=(*parent.MODULES,'src/autorole/data/paid_counterfactual.py','scripts/data/audit_dipco_crossed_delivery.py')
DELAYS=tuple(itertools.product((0,1),repeat=3));ZERO=(0,0,0)


def require(x,message):
    if not x:raise ValueError(message)


def key(quota,action_delay,delivery):
    return f'K{quota}_A'+''.join(map(str,action_delay))+'_D'+''.join(map(str,delivery))


def contrasts(values):
    f00,f01,f10,f11=values
    return {'total':f11-f00,'delivery_at_A0':f01-f00,'delivery_at_Ad':f11-f10,
            'action_at_zero_delivery':f10-f00,'action_at_d_delivery':f11-f01,
            'interaction':f11-f10-f01+f00}


def require_natural(replay,archive,identity,quality,original):
    require(np.array_equal(replay['predictions'],archive[identity+'__predictions']),'natural predictions exact')
    require(np.allclose(replay['readout'],archive[identity+'__readout'],rtol=1e-12,atol=1e-12),'natural full readout parity')
    require(np.array_equal(replay['cache_source_tick'],archive[identity+'__cache_source_tick']),'natural cache epochs exact')
    require(quality==original['quality'],'natural quality exact')
    for new,old in (('selected_windows','selected_windows'),('delivered_reports','unique_reports_delivered_by_lastdeadline'),
                    ('pending_reports','pending_reports_at_end'),('membershipchanges','membership_state_changes'),('maskchange_epochs','membership_mask_change_epochs')):
        require(replay['cost'][new]==original['cost'][old],'natural charged resource facts exact')


def evaluate(reports,out,report):
    require(reports['summary']['analysis']['opportunity_gate'] is False,'parent gate remains false')
    require(reports['replay']['verified']['verified_rows']==968,'parent independently replayed')
    with np.load(PARENT/'prepare/prepared_private.npz',allow_pickle=False) as z:
        y=z['targets'].copy();prior=z['FIT_prior'].copy();post=z['band_int8__posterior_f32__posteriors'].copy()
    rows={};arrays={};natural=0
    for quota in (1,2):
        with np.load(PARENT/f'K{quota}/trajectories_private.npz',allow_pickle=False) as z:
            originals={tuple(row['delay']):row for row in reports[f'K{quota}']['runs'] if row['profile']=='band_int8' and row['channel']=='posterior_f32' and row['policy']=='history_confidence'}
            require(set(originals)==set(DELAYS),'every original delay trace')
            actions={delay:z[row['id']+'__action_mask'].copy() for delay,row in originals.items()}
            pairs=sorted({(d,d) for d in DELAYS}|{(ZERO,d) for d in DELAYS}|{(d,ZERO) for d in DELAYS})
            for action_delay,delivery in pairs:
                identity=key(quota,action_delay,delivery);action=actions[action_delay]
                replay=replay_actions(post,action,delivery,prior);quality=scoring.quality(y,replay['predictions']);c=replay['cost'];n=c['selected_windows']
                if action_delay==delivery:
                    require_natural(replay,z,originals[delivery]['id'],quality,originals[delivery]);natural+=1
                rows[identity]={'id':identity,'quota':quota,'action_trace_from_delay':list(action_delay),'delivery':list(delivery),
                                'natural_cell':action_delay==delivery,'quality':quality,
                                'class2_recall':quality['confusion'][2][2]/sum(quality['confusion'][2]),
                                'resource_facts':{**c,'logical_waveform_samples_processed':16000*n,'full_report_TX_bytes':15*n,'full_report_RX_bytes':15*n},
                                'counterfactual_scope':'clamped existing actions; no deployable controller or efficiency claim'}
                arrays[identity+'__action_mask']=action
                for field in ('predictions','readout','cache_source_tick'):arrays[identity+'__'+field]=replay[field]
    require(len(rows)==44 and natural==16,'all44 unique replays and16 natural checks')
    cells=[]
    for quota,delay in itertools.product((1,2),DELAYS[1:]):
        ids=[key(quota,ZERO,ZERO),key(quota,ZERO,delay),key(quota,delay,ZERO),key(quota,delay,delay)]
        values=[rows[i]['quality']['macroF1'] for i in ids]
        a0=arrays[ids[0]+'__action_mask'];ad=arrays[ids[2]+'__action_mask']
        cells.append({'quota':quota,'delay':list(delay),'cell_ids':ids,'joint_macroF1':values,'contrasts':contrasts(values),
                      'action_mask_hamming_distance':int(np.count_nonzero(a0!=ad))})
    np.savez_compressed(out/'trajectories_private.npz',**arrays)
    report.update(complete=True,unique_replays=list(rows.values()),four_cell_records=cells,
                  natural_reproduction_count=natural,unique_replay_count=44,reported_cell_reference_count=56,
                  parent603_gate_remains_false=True,old599_physical_joint_gate_remains_false=True,
                  interpretation='Posthoc diagnostic of total and crossed pathways in an exogenous nominal simulator; no unique additive attribution, new gate, deployable clamped policy, physical clock or fresh confirmation.')


def main():
    head,dirty=repository_state(ROOT);raw=committed_bytes(CONFIG,ROOT,head);cfg=yaml.safe_load(raw)
    require(cfg['schema']=='autorole.dipco.crossed-delivery.v1' and cfg['status']=='frozen_posthoc_fixed_action_diagnostic_not_policy_admission','frozen diagnostic')
    require(cfg['design']['unique_replays']==44 and cfg['design']['four_cell_records']==14,'fixed complete design')
    provenance={'commit':head,'git_status':dirty.splitlines(),'config':str(CONFIG.relative_to(ROOT)),'config_sha256':hashlib.sha256(raw).hexdigest(),
                'argv':sys.argv,'python':sys.version,'numpy':np.__version__,'module_sha256':{p:hashlib.sha256(committed_bytes(ROOT/p,ROOT,head)).hexdigest() for p in MODULES}}
    out=sources.headers.metadata.output_guard(BASE/'audit');out.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    report={'schema':'autorole.dipco.crossed-delivery-result.v1','complete':False,'provenance':provenance,'new_GETs':0,
            'selector_rerun_or_models_trained':False,'deployable_policy_role_or_physical_claim':False}
    try:
        sources.headers.metadata.archive.establish_resources();report['resources']=sources.headers.metadata.archive.resource_gate()
        reports,bindings=sources.authenticate_reports(cfg['source']['reports']);report['input_bindings']=bindings
        evaluate(reports,out,report)
    except Exception as error:report['terminal_error']=f'{type(error).__name__}: {error}'
    files=[p for p in sorted(out.iterdir()) if p.is_file()]
    report.update(elapsed_seconds=time.monotonic()-started,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  external_process_timeout_seconds=25,artifacts=[file_evidence(p,purpose='fixed_action_crossed_diagnostic') for p in files])
    if report['elapsed_seconds']>25:report.update(complete=False,terminal_error='StageBudgetExceeded')
    body=(json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    require(len(body)+sum(p.stat().st_size for p in files)<=8<<20,'stage cap')
    sources.headers.metadata.archive.exclusive(out/'result.json',body);print(json.dumps({k:report.get(k) for k in ('complete','terminal_error')}))
    return 0 if report['complete'] else 1


if __name__=='__main__':raise SystemExit(main())
