#!/usr/bin/env python3
"""Fixed-time diagnostic using only four raw crossfit prediction tables."""
from __future__ import annotations
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import yaml
from autorole.models.widar_readout_position import point_indices,point_quality,prefix_cost,compare_groups
from autorole.utils.provenance import committed_bytes,file_evidence,repository_state,write_exclusive_json
ROOT=Path(__file__).resolve().parents[2];CONFIG=ROOT/'configs/tasks/widar_readout_position_v1.yaml'
BASE=ROOT/'outputs/p1r_activity/widar_readout_position_v1'
def require(ok,message):
    if not ok:raise ValueError(message)
def ev(p,purpose):return file_evidence(Path(p),purpose=purpose)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load_inputs():
    head,_=repository_state(ROOT);cfg=yaml.safe_load(committed_bytes(CONFIG,ROOT,head));require(cfg['schema']=='autorole.widar-readout-position.v1','diagnostic config')
    wanted={cfg['parent']['id']:cfg['parent']['index_row_sha256'],cfg['source']['source_index_id']:cfg['source']['source_index_row_sha256']};rows={}
    with (ROOT/'EXPERIMENT_INDEX.jsonl').open('rb') as stream:
        for line in stream:
            row=json.loads(line)
            if row['id'] in wanted:
                require(hashlib.sha256(line.rstrip(b'\n')).hexdigest()==wanted[row['id']],'immutable indexed source row')
                rows[row['id']]=row
    require(set(rows)==set(wanted),'both indexed parents')
    tables={k:{a['path']:a for a in row['artifacts']} for k,row in rows.items()};bindings=[ev(CONFIG,'frozen readout diagnostic')]
    def verify(path,table,purpose):
        path=Path(path);path=path if path.is_absolute() else ROOT/path;relative=str(path.relative_to(ROOT));require(relative in table,'indexed allowlisted input')
        a=ev(path,purpose);expected=table[relative];require(a['sha256']==expected['sha256'] and a['size_bytes']==expected['size_bytes'],'input size/SHA before numeric read')
        bindings.append(a);return path
    parent=ROOT/cfg['parent']['result'];require(sha(parent)==cfg['parent']['result_sha256'],'parent result SHA');bindings.append(ev(parent,'parent negative review bytes only'))
    zero=ROOT/cfg['source']['zero_energy_evidence'];require(sha(zero)==cfg['source']['zero_energy_evidence_sha256'],'zeroenergy evidence pin')
    q=json.loads(zero.read_text());require(q['unique_source_quality_totals']['zero_energy_packets']==0 and q['FIT_node_trials']==24,'entire same FIT cohort zeroenergy evidence')
    bindings.append(ev(zero,'positive-energy cost formula qualification'))
    source_table=tables[cfg['source']['source_index_id']];prep=verify(cfg['source']['prepare'],source_table,'parent cohort metadata')
    require(sha(prep)==cfg['source']['prepare_sha256'],'prepare pin');members=json.loads(prep.read_text())['members']
    keys=[(m['gesture'],m['repetition'],m['receiver']) for m in members]
    require(len(keys)==48 and set(keys)=={(g,d,r) for g in range(1,7) for d in range(1,5) for r in (1,2)},'parent metadata roster')
    require(all(m['split']==('FIT' if m['repetition'] in (1,2) else 'DEV') for m in members),'original split metadata')
    sources={}
    for m in members:
        if m['split']!='FIT':continue
        key=m['trial_id']+'_r'+str(m['receiver']);path=verify(m['arrays']['path'],source_table,'FIT prefix count/timestamp arrays')
        with np.load(path,allow_pickle=False) as z:arrays={k:z[k].copy() for k in cfg['source']['source_NPZ_keys']}
        sources[key]=dict(meta={k:m[k] for k in ('gesture','repetition','receiver','trial_id','records','windows')},arrays=arrays,work=m['work'])
    require(len(sources)==24 and sum(s['meta']['records'] for s in sources.values())==q['unique_source_quality_totals']['records'],'same zeroenergy-qualified FIT sources')
    cases={};parent_table=tables[cfg['parent']['id']]
    for fold in ('f12','f21'):
        for profile in ('cheap','full'):
            case=fold+'_'+profile+'_raw';folder=ROOT/cfg['parent']['base']/'fits'/case
            report_path=verify(folder/'result.json',parent_table,'unchanged raw crossfit report');report=json.loads(report_path.read_text())
            require(report['complete'] and report['case']==case and report['arm']=='raw' and report['fold']==fold and report['profile']==profile,'raw case identity')
            require(report['assess_repetition']==(2 if fold=='f12' else 1),'crossfit held repetition')
            path=verify(folder/'arrays.npz',parent_table,'existing raw prediction table')
            with np.load(path,allow_pickle=False) as z:arrays={k:z[k].copy() for k in cfg['source']['prediction_NPZ_keys']}
            cases[case]=dict(arrays=arrays,report=report)
    return dict(config=cfg,cases=cases,sources=sources,input_bindings=bindings)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.parse_args();out=BASE/'primary';out.mkdir(parents=True,exist_ok=False)
    start=time.monotonic();head,dirty=repository_state(ROOT)
    result=dict(schema='autorole.widar-readout-position-primary.v1',complete=False,provenance=dict(commit=head,git_status=dirty.splitlines()),
                original_DEV_numeric_files_opened=0,new_fits=0,new_network_requests=0,parameter_archives_opened=0,centered_archives_opened=0)
    try:
        inputs=load_inputs();cfg=inputs['config'];groups=[];collected=[]
        for case_index,(case,item) in enumerate(inputs['cases'].items()):
            fold,profile,_=case.split('_');arrays=item['arrays']
            for deadline in cfg['readouts']['nominal_local_us']:
                ix=point_indices(arrays,fold,deadline);quality=point_quality(arrays,ix);costrows=[]
                for i in ix:
                    key=str(arrays['trials'][i]);costrows.append(dict(member_key=key,**prefix_cost(inputs['sources'][key],profile,deadline)))
                    collected.append(dict(case_index=case_index,deadline_us=deadline,label=int(arrays['labels'][i]),
                        repetition=int(arrays['repetitions'][i]),receiver=int(arrays['receivers'][i]),trial=str(arrays['trials'][i]),
                        source_row_index=int(i),probability=arrays['pint8'][i].tolist()))
                totals={k:sum(row[k] for row in costrows) for k in costrows[0] if k!='member_key'}
                dim=60 if profile=='cheap' else 124
                state=dict(named_reference_bytes=20,named_recent_history_bytes=208+(64 if profile=='full' else 0),
                    named_history_plus_reference_bytes=228+(64 if profile=='full' else 0),head_parameter_bytes=6*dim+24,
                    scaler_float64_bytes=16*dim,scale_parameter_bytes=16,head_input_int8_bytes=dim,accumulator_payload_bytes=24)
                groups.append(dict(case=case,fold=fold,profile=profile,deadline_us=deadline,quality=quality,
                    costs=dict(execution_totals=totals,state_per_node=state),
                    per_node_costs=costrows,source_row_indices=ix.tolist()))
        contrasts=compare_groups(groups,cfg['evaluation']['support_bothfolds_required'])
        point_arrays=dict(case_index=np.asarray([r['case_index'] for r in collected],np.int8),
            deadline_us=np.asarray([r['deadline_us'] for r in collected],np.int64),
            labels=np.asarray([r['label'] for r in collected],np.int64),repetitions=np.asarray([r['repetition'] for r in collected],np.int8),
            receivers=np.asarray([r['receiver'] for r in collected],np.int8),trials=np.asarray([r['trial'] for r in collected]),
            source_row_index=np.asarray([r['source_row_index'] for r in collected],np.int64),
            probabilities=np.asarray([r['probability'] for r in collected],np.float64))
        require(len(groups)==12 and len(collected)==144,'all fixed case/time/trial rows')
        np.savez_compressed(out/'point_rows.npz',**point_arrays)
        result.update(complete=True,groups=groups,case_order=list(inputs['cases']),contrasts=contrasts,
            support_bothfolds=all(r['support'] for r in contrasts.values()),selected_rows=144,whole_trials=12,
            node_trials=24,assessment_wholetrials_perfold=6,points_percase=3,
            point_arrays=ev(out/'point_rows.npz','selected frozen raw prediction rows'),
            input_bindings=inputs['input_bindings'],parent636_638_gates_unchanged=True,publication_goal_ACTIVE=True,
            cost_scope='All prefix jobs/records/warmup/prior scheduled heads; selected reference arithmetic and named per-node payloads, not total machine instructions or physical energy/latency/peakRAM.')
    except Exception as error:result['terminal_error']=type(error).__name__+': '+str(error)
    result['elapsed_seconds']=time.monotonic()-start
    require(sum(p.stat().st_size for p in out.iterdir() if p.is_file())+len(json.dumps(result))<=8<<20,'derived output cap')
    write_exclusive_json(out/'result.json',result);print(json.dumps({k:result.get(k) for k in ('complete','support_bothfolds','selected_rows','terminal_error')}))
    return 0 if result['complete'] else 1
if __name__=='__main__':raise SystemExit(main())
