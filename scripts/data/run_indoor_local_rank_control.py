#!/usr/bin/env python3
"""Pooled local utility quantile control on a later decoder-training segment."""
import argparse
from dataclasses import asdict
import hashlib
import io
import json
import os
import subprocess
import sys
import time

from run_indoor_local_timing import ROOT, load_config as load_timing, schedules, evaluate_schedule
from run_indoor_local_student_validation import restore_models
from run_indoor_local_utility_capacity import quadratic
from run_indoor_local_timing_validation import pack_arm, verify_arrays
from run_indoor_local_control import audit_saved_result
from run_indoor_spatial_received_covariance import _sha, _inside_output, _exclusive_json

CONFIG=ROOT/'configs/tasks/indoor_local_rank_control.yaml'


def load_config():
    import yaml
    content=CONFIG.read_bytes();cfg=yaml.safe_load(content)
    expected={'id':'indoor_local_rank_control_v1','fit_steps':650,'ridge_alpha':.001,
        'calibration_quantile':20/26,'segment_start':859,'segment_steps':859,'sourcefree_steps':105,
        'maximum_projection_seconds':600,'label_sha256':'2b2e53d88f706ef9dbe5784f36657a8436bed8efae28f9db68818060a078839e',
        'label_npz_sha256':'403ba6a1ee48c9bac014a645cdc02db3053906a27202368e1832d3a71b4cd78b'}
    if any(cfg.get(k)!=v for k,v in expected.items()):raise ValueError('rank control design changed')
    tc,pc,base,snapshots=load_timing();snapshots[CONFIG]=content
    return cfg,tc,pc,base,snapshots


def fit_shared(parent, arrays, cfg):
    import numpy as np
    from autorole.data.local_risk import fit_signed_utility
    xs,ys,cals=[],[],[]
    for key,row in sorted(parent['result']['rows'].items()):
        x=arrays[row['features']['array_key']]
        labels=[arrays[r['effects']['array_key']].mean((2,3)) for _,r in sorted(row['models'].items())]
        if len(labels)!=2 or x.shape!=(858,13,11):raise ValueError('training panel changed')
        target=np.mean(labels,axis=0);cut=cfg['fit_steps']
        xs.append(x[:cut].reshape(-1,11));ys.append(target[:cut].ravel());cals.append(x[cut:].reshape(-1,11))
    if len(xs)!=4:raise ValueError('all four contexts required')
    x,y,cal=np.concatenate(xs),np.concatenate(ys),np.concatenate(cals)
    model=fit_signed_utility(quadratic(x),y,alpha=cfg['ridge_alpha'])
    scores=model.predict(quadratic(cal));threshold=float(np.quantile(scores,cfg['calibration_quantile']))
    return model,threshold,{'model':model.to_dict(),'threshold':threshold,'fit_rows':len(y),
        'calibration_rows':len(cal),'label_models_averaged':2,'fit_target_mean':float(y.mean()),
        'calibration_score_quantiles':np.quantile(scores,[0,.25,.5,.75,1]).tolist()}


def evaluate(values,mesh,models,model,threshold,seed,pc,tc):
    import numpy as np
    from autorole.data.local_control_loop import QuotaSensingPolicy,run_local_control
    from autorole.data.local_risk import risk_features
    policies=[QuotaSensingPolicy(lambda view:float(model.predict(quadratic(risk_features(view)[None,:]))[0]),
                                 threshold=threshold) for _ in range(13)]
    stamp=time.perf_counter();dynamic=run_local_control(values,policies,mesh,credit_capacity=123)
    control_seconds=time.perf_counter()-stamp
    plans=schedules(len(values),seed,pc,tc)
    plans={'static_pair':plans['static_pair'],'periodic_staggered':plans['periodic_staggered'],'quota_utility':dynamic.sense}
    arms={name:evaluate_schedule(values,a,mesh,models,tc,retain_arrays=True) for name,a in plans.items()}
    if arms['quota_utility']['costs']!=asdict(dynamic.costs):raise ValueError('dynamic replay costs changed')
    arms['quota_utility'].update(control_seconds=control_seconds,score_calls=sum(p.score_calls for p in policies))
    for name,arm in arms.items():
        if not np.all(plans[name][1:].reshape(-1,26,13).sum(1)==6):raise ValueError('quota differs')
        for key in ('sense_count','report_count','receive_count','tx_bytes','rx_bytes','listening_node_slots','policy_evaluations'):
            if arm['costs'][key]!=arms['static_pair']['costs'][key]:raise ValueError('cost mismatch '+key)
    comparisons={}
    for baseline in ('static_pair','periodic_staggered'):
        comparisons[baseline]={}
        for name,variant in arms['quota_utility']['variants'].items():
            ref=arms[baseline]['variants'][name];a=np.asarray(variant['per_node_channel_mse']);b=np.asarray(ref['per_node_channel_mse'])
            comparisons[baseline][name]={'relative_gain_percent':100*(ref['full_field_mse']-variant['full_field_mse'])/ref['full_field_mse'],
                'absolute_gain':ref['full_field_mse']-variant['full_field_mse'],
                'per_channel_gain_percent':(100*(b.mean(0)-a.mean(0))/b.mean(0)).tolist(),
                'worse_node_channel_count':int((a>b).sum())}
    return {'arms':arms,'comparisons':comparisons}


def projected_seconds(seconds,cfg):
    return 1.25*seconds*(cfg['segment_steps']-1)/(cfg['sourcefree_steps']-1)


def main(argv=None, *, design_loader=load_config, evaluator=evaluate, prepare_controller=fit_shared):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--allow-source-check',action='store_true')
    args=parser.parse_args(argv);cfg,tc,pc,base,snapshots=design_loader()
    if not args.allow_source_check:
        print(json.dumps({'ready':True,'opens_source':False,'writes_output':False}));return 0
    if any(os.environ.get(k)!='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')):
        raise ValueError('single numerical threads required')
    output,npz=(_inside_output(ROOT/cfg[k]) for k in ('output_json','output_npz'))
    if output.exists() or npz.exists():raise FileExistsError('output exists')
    for path,digest in [(tc['parent_result'],tc['parent_sha256']),(cfg['label_result'],cfg['label_sha256']),
                        (base['source_boundary'],base['source_boundary_sha256'])]:
        if _sha(ROOT/path)!=digest:raise ValueError('parent or source boundary changed')
    parent=json.loads((ROOT/tc['parent_result']).read_text());labels=json.loads((ROOT/cfg['label_result']).read_text())
    if parent['config']!=pc:raise ValueError('decoder config changed')
    path=ROOT/labels['config']['output_npz']
    if _sha(path)!=cfg['label_npz_sha256']:raise ValueError('label arrays changed')
    sys.path.insert(0,str(ROOT/'src'))
    import numpy as np
    import torch
    from autorole.data.indoor_spatial_finitehop import geometry_connected_radius
    started=time.perf_counter()
    with np.load(path,allow_pickle=False) as arrays:model,threshold,fit=prepare_controller(labels,arrays,cfg)
    fit_seconds=time.perf_counter()-started;models=restore_models(parent)
    mesh,_=geometry_connected_radius(np.eye(13));values=np.random.default_rng(2026091213).normal(size=(cfg['sourcefree_steps'],13,2))
    stamp=time.perf_counter();probe={};arrays={}
    for seed in pc['roster_seeds']:
        panel=evaluator(values,mesh,models,model,threshold,seed,pc,tc)
        panel['arms']={n:pack_arm(a,arrays,f'r{seed}_{n}') for n,a in panel['arms'].items()};probe[str(seed)]=panel
    buffer=io.BytesIO();np.savez_compressed(buffer,**arrays);buffer.seek(0);verify_arrays(buffer,arrays);json.dumps(probe,allow_nan=False)
    estimate=fit_seconds+projected_seconds(time.perf_counter()-stamp,cfg)
    print(json.dumps({'stage':'sourcefree_cost','projected_seconds':estimate}),flush=True)
    result={'status':'SOURCEFREE_COST_EXCEEDED','projected_seconds':estimate,'fit':fit,'fit_seconds':fit_seconds,
        'decoder_training':False,'held_opened':False,'rosters':{}}
    arrays={}
    if estimate<=cfg['maximum_projection_seconds']:
        from autorole.data.indoor_spatial_patterns_loader import load_development_campaign
        from autorole.data.indoor_spatial_gaussian_calibration import split_and_bin
        source=load_development_campaign('Sample00')
        if not np.all(np.diff(source.local_timestamp_us)==10_000_000):raise ValueError('cadence changed')
        mesh,geometry=geometry_connected_radius(source.positions_m)
        if geometry!=parent['result']['geometry']:raise ValueError('geometry changed')
        raw=np.stack([split_and_bin(getattr(source,n),30)[0] for n in pc['channels']],-1)
        start=cfg['segment_start'];segment=raw[start:start+cfg['segment_steps']]
        if len(segment)!=cfg['segment_steps']:raise ValueError('segment length changed')
        norm=parent['result']['normalization'];values=(segment-norm['shared_channel_mean'])/norm['shared_channel_scale']
        for seed in pc['roster_seeds']:
            print(json.dumps({'stage':'evaluate','roster':seed,'start':start,'steps':len(values)}),flush=True)
            result['rosters'][str(seed)]={'training_policy_diagnostic':evaluator(values,mesh,models,model,threshold,seed,pc,tc)}
        result.update(geometry=geometry,normalization=norm,status=cfg.get('completion_status','LOCAL_RANK_CONTROL_PILOT_COMPLETE'))
        result['timing_audit']=audit_saved_result(result)
        for seed,phases in result['rosters'].items():
            for phase,panel in phases.items():panel['arms']={n:pack_arm(a,arrays,f'r{seed}_{n}') for n,a in panel['arms'].items()}
        npz.parent.mkdir(parents=True,exist_ok=True)
        with npz.open('xb') as stream:np.savez_compressed(stream,**arrays)
        verify_arrays(npz,arrays);result['array_artifact']={'path':cfg['output_npz'],'sha256':_sha(npz),'size_bytes':npz.stat().st_size}
    if any(p.read_bytes()!=b for p,b in snapshots.items()):raise ValueError('config changed during run')
    _exclusive_json(output,{'schema':cfg['schema'],'config':cfg,'result':result,'elapsed_seconds':time.perf_counter()-started,
        'provenance':{'commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            'git_status':subprocess.check_output(['git','status','--short'],text=True),'numpy_version':np.__version__,'torch_version':torch.__version__,
            'configs':{str(p.relative_to(ROOT)):hashlib.sha256(b).hexdigest() for p,b in snapshots.items()},'command':sys.argv}})
    print(json.dumps({'status':result['status'],'output':str(output)}),flush=True);return 0


if __name__=='__main__':raise SystemExit(main())
