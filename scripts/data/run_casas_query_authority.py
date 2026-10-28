#!/usr/bin/env python3
"""Finite-byte local query authority, on consumed development days only."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import resource
import sys
import time

import numpy as np
import yaml

import audit_sensorscope_metadata as resources
import casas_lease_io as parent
import run_casas_teacher_exposure as teacher
import run_casas_common_receiver as metrics
from autorole.data.casas_context import receiver_features
from autorole.data.casas_lease_learning import choose_modes
from autorole.data.casas_lease_receiver import PaidReceiver
from autorole.data.casas_lease_sender import PendingSender
from autorole.data.casas_query_authority import TokenAuthority, lease_grants, explicit_grants
from autorole.models.soft_code import predict_proba
from autorole.utils.provenance import committed_bytes, file_evidence, repository_state, verify_file_evidence, write_exclusive_json

ROOT = parent.ROOT
BASE = ROOT/'outputs/p1r_activity/casas_query_authority_v1'
CONFIG = ROOT/'configs/tasks/casas_query_authority_v1.yaml'
POLICIES = ('static', 'cyclic', 'alternating', 'excluded')
TRANSPORTS = ('persistent', 'explicit')
MODULES = ('scripts/data/run_casas_query_authority.py', 'src/autorole/data/casas_query_authority.py', *teacher.MODULES)
req, sha, plain = teacher.req, teacher.sha, teacher.plain


def cfgload():
    head, dirty = repository_state(ROOT)
    cfg = yaml.safe_load(committed_bytes(CONFIG, ROOT, head))
    req(cfg['schema']=='autorole.casas.query-authority.v1' and cfg['status']=='frozen_exploratory_finite_byte_authority_feasibility', 'authority config')
    req(cfg['policies']==list(POLICIES) and cfg['transports']==list(TRANSPORTS) and cfg['protocol']['lease_ticks']==30 and
        cfg['protocol']['grant_bytes']==6 and cfg['evaluation']['quality_tolerance_macroF1']==.005, 'frozen authority roster')
    return cfg, {'commit':head, 'git_status':dirty.splitlines(), 'argv':sys.argv, 'python':sys.version,
                 'config_sha256':sha(CONFIG), 'module_sha256':{p:hashlib.sha256(committed_bytes(ROOT/p, ROOT, head)).hexdigest() for p in MODULES}}


def inputs(cfg, bindings):
    path = ROOT/cfg['parent']['result']; req(sha(path)==cfg['parent']['sha256'], 'pinned618 proof')
    proof=json.loads(path.read_text())
    req(proof.get('complete') is True and proof.get('all_required_proofs_complete') is True and
        proof.get('primary_protocol_improvement_gate') is True, 'qualified618 required')
    for item in proof['input_bindings']: verify_file_evidence(item)
    bindings.append(file_evidence(path,purpose='qualified618 protocol effect'))
    oldcfg,_=teacher.cfgload()
    req(proof['provenance']['config_sha256']==sha(teacher.CONFIG), '618 config identity')
    return teacher.inputs(oldcfg,bindings)


def models(cfg, bindings, fold):
    source=inputs(cfg,bindings);pair=teacher.pair(source,fold);head=source.model(fold,'task')
    report=teacher.prior(teacher.stage_name('fit',fold,arm='excluded'),bindings)
    req(report['normal_equation_relative_residual']<=1e-8,'frozen618 utility certificate')
    path=teacher.BASE/teacher.stage_name('fit',fold,arm='excluded')/'model.json'
    bindings.append(file_evidence(path,purpose='fixed618 excluded predictor'))
    return pair,head,json.loads(path.read_text())


def stage_name(fold,day,transport,policy):
    return f'run_f{fold}_d{day}_{transport}_{policy}'


def prior(name, bindings):
    path=BASE/name/'result.json';value=json.loads(path.read_text())
    req(value.get('complete') is True and value['stage']==name and value['provenance']['config_sha256']==sha(CONFIG) and
        value['provenance']['module_sha256']=={p:sha(ROOT/p) for p in MODULES},'completed authority producer')
    for item in (*value.get('artifacts',()),*value.get('input_bindings',())): verify_file_evidence(item)
    bindings.append(file_evidence(path,purpose='completed authority producer '+name));return value


def load_npz(path):
    with np.load(path,allow_pickle=False) as value:return {k:value[k].copy() for k in value.files}


def mode_choice(policy,local,receiver,utility):
    if policy=='static':return 1
    if policy=='cyclic':return 0
    if policy=='alternating':return (local//30)%2
    req(policy=='excluded' and utility is not None,'authority policy')
    return int(choose_modes(utility,receiver_features(receiver.snapshot()))[0])


def public_pair(mode,pair,tick):
    return tuple(pair) if mode else tuple(sorted(((2*tick)%31,(2*tick+1)%31)))


def packet_batch(transport,mode,pair,tick,local,lease_packets):
    phase=local%30
    if transport=='persistent':return lease_packets[2*phase:2*phase+2]
    req(transport=='explicit','transport')
    return explicit_grants(public_pair(mode,pair,tick+1),tick) if phase%2==0 else ()


def simulate(out,on,off,y,scored,pair,offset,transport,policy,utility=None):
    """Choose before source access; nodes derive each query only from local tokens."""
    req(on.shape==off.shape and on.ndim==2 and on.shape[1]==31 and len(on)==len(y)==len(scored) and len(on)%30==0,'timeline arrays')
    req(transport in TRANSPORTS and policy in POLICIES,'simulation roster')
    sender,receiver,authority=PendingSender(offset),PaidReceiver(offset),TokenAuthority()
    snapshots={k:[] for k in parent.FIELDS};costs={};features=[];ticks=[];boundaries=[];bticks=[];modes=[];jobs=[];grants=[]
    mode=0;lease_packets=()
    for local in range(len(on)):
        tick=offset+local
        if local%30==0:
            boundaries.append(receiver_features(receiver.snapshot())[0]);bticks.append(tick)
            mode=mode_choice(policy,local,receiver,utility);modes.append(mode)
            lease_packets=lease_grants('static' if mode else 'cyclic',pair,tick) if transport=='persistent' else ()
        packets=packet_batch(transport,mode,pair,tick,local,lease_packets)
        received=authority.receive_batch(packets,tick)
        queries=authority.active_queries(tick)
        req(len(queries) in (0,2) and (not packets or not queries),'grant/data mutual exclusion')
        expected=public_pair(mode,pair,tick) if queries else ()
        req(queries==expected,'local tokens disagree with paid controller grants')
        # This is the first source-count access in the loop. Grants and choices are fixed.
        sent=sender.step(on[local],off[local],queries);obs=receiver.step(sent['jobs'])
        for key in parent.FIELDS:snapshots[key].append(obs[key][0])
        if scored[local]:features.append(receiver_features(obs)[0]);ticks.append(tick)
        jobs.append([[*j[:9],bytes(j[9]).hex(),*j[10:]] for j in sent['jobs']])
        if packets:grants.append([local,[p.hex() for p in packets]])
        control=6*len(packets);raw=sent['tx_bytes'];calls=int(policy=='excluded' and local%30==0)
        row={'raw_TX_bytes':raw,'raw_RX_bytes':raw,'control_TX_bytes':control,'control_RX_bytes':control,
             'TX_bytes':raw+control,'RX_bytes':raw+control,'data_queries':len(queries),
             'missed_public_query_opportunities':2-len(queries),'all_node_history_updates':31,
             'slot_tests':sent['slot_tests'],'expired_records':len(sent['expired']),
             'B12_overflows':int(raw+control>12),'aggregate_RX_cap_overflows':int(raw+control>12),
             'individual_recipient_B12_overflows':int(max(raw,6 if packets else 0)>12),
             'authority_eligibility_predicate_calls':31,'authority_expiry_slot_visits':31,
             'authority_token_slot_reads':62+len(packets),
             'authority_grant_validations':len(packets),'authority_grant_packet_bytes_read':control,
             'grant_activation_delay_ticks_sum':sum(g.valid_from-tick for g in received),
             'handover_first_data_delay_ticks':(1 if transport=='explicit' or mode else 16) if local%30==0 else 0,
             'controller_grant_words_generated':len(packets),'controller_mode_decisions':int(local%30==0),
             'logical_task_readout_MACs':806*11,'utility_decision_calls':calls,'utility_prediction_MACs':806*calls,
             'utility_scaler_subtractions':806*calls,'utility_scaler_divisions':806*calls,
             'utility_bias_adds':calls,'utility_comparisons':calls}
        for key,value in row.items():costs.setdefault(key,[]).append(value)
    np.savez_compressed(out/'snapshot_fields.npz',**{k:np.asarray(v) for k,v in snapshots.items()})
    features=np.asarray(features,np.float64).reshape(-1,806);ticks=np.asarray(ticks,np.int64)
    np.savez_compressed(out/'rows.npz',features=features,scene_ticks=ticks,target_ids_private=y[ticks-offset])
    np.savez_compressed(out/'boundary.npz',features=np.asarray(boundaries),scene_ticks=np.asarray(bticks,np.int64),modes=np.asarray(modes,np.uint8))
    np.savez_compressed(out/'costs.npz',**{k:np.asarray(v,np.int64) for k,v in costs.items()})
    for name,value in (('trace_jobs',jobs),('grants',grants)):
        (out/(name+'.json.gz')).write_bytes(gzip.compress(json.dumps(value,separators=(',',':')).encode(),mtime=0))
    (out/'final_state.bin').write_bytes(sender.snapshot()['final_bytes'])
    (out/'authority_state.bin').write_bytes(authority.snapshot(offset+len(on)-1))
    return {'ticks':len(on),'onsets':int(scored.sum()),'costs':{k:int(sum(v)) for k,v in costs.items()},
            'analytical_private_state_bytes':149,'analytical_host_state_bytes':150,
            'node_state_scope':'143B original logical sender including clock plus6B token; host150B analytical not measured RAM',
            'controller_authority_table_bytes':186,'task_model_scaler_bytes_float64':83912,
            'utility_model_scaler_bytes_float64':19352 if policy=='excluded' else 0,
            'information_guard':'pre-source own paid receiver choice; query solely addressed token plus ownID and existing public logical clock',
            'cost_scope':'application bytes and logical work; all31 sensing/history updates; no measured framing CPU radio energy or latency',
            'latency_scope':'grant activation and handover delay in public10s logical ticks; no physical network latency',
            'held_labels_used_for_policy':False}


def run_day(cfg,out,bindings,fold,day,transport,policy):
    req(day in parent.days(fold,held=True),'held-once outer roster')
    pair,head,utility=models(cfg,bindings,fold);oldcfg,_=parent.cfgload()
    on,off,y,scored=parent.load_source(oldcfg,bindings);lo=day*8640;hi=lo+8640
    result=simulate(out,on[lo:hi],off[lo:hi],y[lo:hi],scored[lo:hi],pair,lo,transport,policy,utility)
    rows=load_npz(out/'rows.npz');prob=predict_proba(head,rows['features'])
    np.savez_compressed(out/'probabilities.npz',probabilities=prob,target_ids_private=rows['target_ids_private'])
    return {**result,'fold':fold,'day':day,'transport':transport,'policy':policy,'pair':pair,
            'metrics':metrics.metrics(rows['target_ids_private'],prob)}


def summary(cfg,out,bindings):
    source=inputs(cfg,bindings);old=source.report('summarize');table=[];folds=[]
    for transport in TRANSPORTS:
        for policy in POLICIES:
            probabilities=[];labels=[];totals={};byfold={}
            for fold in (0,1):
                fp=[];fy=[];fc={}
                for day in parent.days(fold,held=True):
                    name=stage_name(fold,day,transport,policy);r=prior(name,bindings)
                    path=BASE/name/'probabilities.npz';bindings.append(file_evidence(path,purpose='exact pooled probability/label input'))
                    a=load_npz(path);fp.append(a['probabilities']);fy.append(a['target_ids_private'])
                    for key,value in r['costs'].items():fc[key]=fc.get(key,0)+value
                byfold[fold]={'metrics':metrics.metrics(np.concatenate(fy),np.concatenate(fp)),'costs':fc}
                probabilities.extend(fp);labels.extend(fy)
                for key,value in fc.items():totals[key]=totals.get(key,0)+value
                folds.append({'fold':fold,'transport':transport,'policy':policy,**byfold[fold]})
            table.append({'transport':transport,'policy':policy,'metrics':metrics.metrics(np.concatenate(labels),np.concatenate(probabilities)),'costs':totals})
    comparisons=[]
    for fold in (0,1):
        p=next(v for v in folds if v['fold']==fold and v['transport']=='persistent' and v['policy']=='excluded')
        e=next(v for v in folds if v['fold']==fold and v['transport']=='explicit' and v['policy']=='excluded')
        comparisons.append({'fold':fold,'NLL_explicit_minus_persistent_nats_per_onset':e['metrics']['NLL_nats_per_onset']-p['metrics']['NLL_nats_per_onset'],
                            'macroF1_persistent_minus_explicit':p['metrics']['macroF1']-e['metrics']['macroF1'],
                            'TX_persistent_minus_explicit_bytes':p['costs']['TX_bytes']-e['costs']['TX_bytes'],
                            'RX_persistent_minus_explicit_bytes':p['costs']['RX_bytes']-e['costs']['RX_bytes']})
    caps=all(v['costs'][key]==0 for v in table for key in ('B12_overflows','aggregate_RX_cap_overflows','individual_recipient_B12_overflows'))
    primary=caps and all(v['NLL_explicit_minus_persistent_nats_per_onset']>0 and v['macroF1_persistent_minus_explicit']>=-.005 and
                        v['TX_persistent_minus_explicit_bytes']<0 and v['RX_persistent_minus_explicit_bytes']<0 for v in comparisons)
    candidate=next(v for v in table if v['policy']=='excluded' and v['transport']=='persistent')
    strong=[v for v in old['table'] if v['policy'] in ('static_without_control_ticks','cyclic_without_control_ticks')]
    def dominates(v):
        control=(v['NLL_nats_per_onset'],-v['macroF1'],v['TX_bytes'],v['RX_bytes'],v['slot_tests'])
        arm=(candidate['metrics']['NLL_nats_per_onset'],-candidate['metrics']['macroF1'],candidate['costs']['TX_bytes'],candidate['costs']['RX_bytes'],candidate['costs']['slot_tests'])
        return all(a<=b for a,b in zip(control,arm)) and any(a<b for a,b in zip(control,arm))
    frontier=not any(dominates(v) for v in strong)
    return {'table':table,'folds':folds,'excluded_fold_contrasts':comparisons,'resource_cap_gate':caps,
            'numerical_primary_protocol_gate':bool(primary),'strong_public_frontier_gate':frontier,
            'numerical_feasibility_gate':bool(primary and frontier),'primary_protocol_gate':None,'feasibility_gate':None,
            'all_required_proofs_complete':False,'retained616_controls':old['table'],
            'retained618_protocol_arms':json.loads((ROOT/cfg['parent']['result']).read_text())['table'],
            'claim_boundary':'transport protocol effect includes histories/action changes; known persistent-interest mechanism, not role novelty/int8/confirmation/paper-ready'}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',choices=('run','summarize'))
    parser.add_argument('--fold',type=int,choices=(0,1));parser.add_argument('--day',type=int,choices=range(10))
    parser.add_argument('--transport',choices=TRANSPORTS);parser.add_argument('--policy',choices=POLICIES);args=parser.parse_args()
    req(all((args.stage=='run')==(v is not None) for v in (args.fold,args.day,args.transport,args.policy)),'stage arguments')
    resources.establish_resources();gate=resources.resource_gate();cfg,provenance=cfgload()
    name=stage_name(args.fold,args.day,args.transport,args.policy) if args.stage=='run' else 'summarize'
    out=BASE/name;req(not out.exists(),'append-only authority stage');out.mkdir(parents=True)
    bindings=[];result={'schema':'autorole.casas.query-authority-result.v1','stage':name,'complete':False,'provenance':provenance,'resources':gate,'input_bindings':bindings};start=time.monotonic()
    try:result.update(run_day(cfg,out,bindings,args.fold,args.day,args.transport,args.policy) if args.stage=='run' else summary(cfg,out,bindings),complete=True)
    except Exception as error:result['terminal_error']=type(error).__name__+': '+str(error)
    result.update(elapsed_seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  artifacts=[file_evidence(p,purpose='finite-byte query authority evidence') for p in sorted(out.iterdir()) if p.is_file()])
    if result['elapsed_seconds']>25:result.update(complete=False,terminal_error='StageBudgetExceeded')
    req(len(json.dumps(plain(result)))+sum(p.stat().st_size for p in out.iterdir())<=8<<20,'stage output cap')
    write_exclusive_json(out/'result.json',plain(result));print(json.dumps({k:result.get(k) for k in ('stage','complete','terminal_error')}))
    return 0 if result['complete'] else 1


if __name__=='__main__':raise SystemExit(main())
