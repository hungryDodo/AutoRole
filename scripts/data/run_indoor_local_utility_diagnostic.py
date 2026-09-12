#!/usr/bin/env python3
"""Train-only local predictability of signed one-step team utility."""
import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
import time

from run_indoor_local_timing import ROOT, load_config as load_timing, schedules
from run_indoor_local_student_validation import restore_models
from run_indoor_local_timing_validation import array_reference, verify_arrays
from run_indoor_spatial_received_covariance import _inside_output, _exclusive_json, _sha

CONFIG = ROOT / 'configs/tasks/indoor_local_utility_diagnostic.yaml'


def projected_seconds(seconds, cfg):
    return 1.25 * seconds * (cfg['train_steps']-1) / (cfg['sourcefree_steps']-1)


def load_config():
    import yaml
    content = CONFIG.read_bytes(); cfg = yaml.safe_load(content)
    expected = {'id': 'indoor_local_utility_diagnostic_v1', 'train_steps': 859,
        'inner_fit_steps': 651, 'sourcefree_steps': 105, 'ridge_alpha': .001,
        'maximum_projection_seconds': 600, 'contexts': ['static_pair', 'periodic_staggered']}
    if any(cfg.get(k) != v for k, v in expected.items()): raise ValueError('utility design changed')
    tc, pc, base, snapshots = load_timing(); snapshots[CONFIG] = content
    return cfg, tc, pc, base, snapshots


def collect(values, actions, graph, models):
    import numpy as np
    import torch
    from autorole.data.local_action_utility import immediate_action_effects
    from autorole.data.local_receipt_history import LocalReceiptHistory
    from autorole.data.local_risk import risk_features
    from autorole.data.local_set_decoder import snapshot_batch
    n, channels = values.shape[1:]
    histories = [LocalReceiptHistory(channels, n-1) for _ in range(n)]
    for node, history in enumerate(histories): history.advance(0, values[0, node])
    features, ownrisk = [], []
    labels = {name: [] for name in models}
    for step in range(1, len(values)):
        views = [h.decision_view(step) for h in histories]
        features.append(np.stack([risk_features(v) for v in views]))
        ownrisk.append(np.mean((values[step] - np.stack([v.own_value for v in views]))**2, axis=-1))
        for name, model in models.items():
            if model.mode != 'direct': raise ValueError('stateless direct decoder required')
            def predict(rows):
                with torch.no_grad():
                    return model(snapshot_batch(rows, channels, n-1))[0].numpy()
            labels[name].append(immediate_action_effects(histories, step, values[step], actions[step], graph, predict_batch=predict))
        for receiver, history in enumerate(histories):
            senders = np.flatnonzero(graph[receiver] & actions[step])
            history.advance(step, values[step, receiver] if actions[step, receiver] else None,
                            [(int(s), values[step, s]) for s in senders])
    return np.asarray(features), np.asarray(ownrisk), {k: np.asarray(v) for k, v in labels.items()}


def score(features, ownrisk, effects, fit_steps, alpha):
    import numpy as np
    from autorole.data.local_risk import fit_risk, fit_signed_utility
    cut = fit_steps - 1
    if not 0 < cut < len(features): raise ValueError('nonempty temporal split required')
    x = features.reshape(-1, features.shape[-1]); y = effects.mean(axis=(2,3)).reshape(-1)
    boundary = cut * features.shape[1]
    own = ownrisk.reshape(-1)
    model = fit_signed_utility(x[:boundary], y[:boundary], alpha=alpha)
    risk = fit_risk(x[:boundary], own[:boundary], alpha=alpha)
    # Fair target comparator: map predicted own risk to team effect using fit only.
    mapping = fit_signed_utility(risk.predict(x[:boundary])[:, None], y[:boundary], alpha=alpha)
    pred = model.predict(x[boundary:]); reference = mapping.predict(risk.predict(x[boundary:])[:, None])
    target = y[boundary:]; constant = float(y[:boundary].mean())
    mse = float(np.mean((pred-target)**2)); baseline = float(np.mean((reference-target)**2))
    constant_mse = float(np.mean((constant-target)**2))
    return {'model': model.to_dict(), 'ownrisk_model': risk.to_dict(), 'ownrisk_mapping': mapping.to_dict(),
        'fit_rows': boundary, 'calibration_rows': len(target), 'fit_target_mean': constant,
        'calibration_target_mean': float(target.mean()), 'negative_label_fraction': float(np.mean(target < 0)),
        'mse': mse, 'ownrisk_mapped_mse': baseline, 'constant_mse': constant_mse,
        'beats_both': mse < baseline and mse < constant_mse,
        'calibration_predictions': pred.tolist(), 'ownrisk_mapped_predictions': reference.tolist()}


def matrix(values, mesh, models, cfg, tc, pc, fit_steps):
    import numpy as np
    graph = np.zeros((13,13), bool)
    for receiver in range(13):
        for sender in mesh.nodes_within_hops(receiver, 1):
            if sender != receiver: graph[receiver,sender] = True
    arrays, rows = {}, {}
    for seed in pc['roster_seeds']:
        plans = schedules(len(values), seed, pc, tc)
        for context in cfg['contexts']:
            print(json.dumps({'stage': 'labels', 'roster': seed, 'context': context, 'steps': len(values)}), flush=True)
            x, own, labels = collect(values, plans[context], graph, models)
            key = f'r{seed}_{context}'
            rows[key] = {'features': array_reference(arrays,key+'_features',x),
                         'ownrisk': array_reference(arrays,key+'_ownrisk',own), 'models': {}}
            for name, effect in labels.items():
                rows[key]['models'][name] = {**score(x,own,effect,fit_steps,cfg['ridge_alpha']),
                    'effects': array_reference(arrays,key+'_'+name,effect)}
    return rows, arrays


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--allow-source-check',action='store_true')
    args=parser.parse_args(argv); cfg,tc,pc,base,snapshots=load_config()
    if not args.allow_source_check:
        print(json.dumps({'ready':True,'opens_source':False,'writes_output':False}));return 0
    if any(os.environ.get(k)!='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')):
        raise ValueError('single numerical threads required')
    output,npz=(_inside_output(ROOT/cfg[k]) for k in ('output_json','output_npz'))
    if output.exists() or npz.exists(): raise FileExistsError('output exists')
    if _sha(ROOT/tc['parent_result'])!=tc['parent_sha256']:raise ValueError('parent changed')
    if _sha(ROOT/base['source_boundary'])!=base['source_boundary_sha256']:raise ValueError('source boundary changed')
    parent=json.loads((ROOT/tc['parent_result']).read_text())
    if parent['config']!=pc:raise ValueError('parent config changed')
    sys.path.insert(0,str(ROOT/'src'))
    import numpy as np
    import torch
    from autorole.data.indoor_spatial_finitehop import geometry_connected_radius
    started=time.perf_counter();models={k:v for k,v in restore_models(parent).items() if '_nopeer_' not in k}
    mesh,_=geometry_connected_radius(np.eye(13))
    values=np.random.default_rng(2026091213).normal(size=(cfg['sourcefree_steps'],13,2))
    stamp=time.perf_counter();rows,arrays=matrix(values,mesh,models,cfg,tc,pc,79)
    buffer=io.BytesIO();np.savez_compressed(buffer,**arrays);buffer.seek(0);verify_arrays(buffer,arrays)
    json.dumps(rows,allow_nan=False)
    estimate=projected_seconds(time.perf_counter()-stamp,cfg)
    print(json.dumps({'stage':'sourcefree_cost','projected_seconds':estimate}),flush=True)
    result={'status':'SOURCEFREE_COST_EXCEEDED','projected_seconds':estimate,'held_opened':False,'decoder_training':False,'rows':{}}
    if estimate<=cfg['maximum_projection_seconds']:
        from autorole.data.indoor_spatial_patterns_loader import load_development_campaign
        from autorole.data.indoor_spatial_gaussian_calibration import split_and_bin
        source=load_development_campaign('Sample00')
        if not np.all(np.diff(source.local_timestamp_us)==10_000_000):raise ValueError('cadence changed')
        mesh,geometry=geometry_connected_radius(source.positions_m)
        if geometry!=parent['result']['geometry']:raise ValueError('geometry changed')
        raw=np.stack([split_and_bin(getattr(source,n),30)[0] for n in pc['channels']],-1)
        if len(raw)<cfg['train_steps']:raise ValueError('insufficient train prefix')
        norm=parent['result']['normalization']
        values=(raw[:cfg['train_steps']]-norm['shared_channel_mean'])/norm['shared_channel_scale']
        rows,arrays=matrix(values,mesh,models,cfg,tc,pc,cfg['inner_fit_steps'])
        npz.parent.mkdir(parents=True,exist_ok=True)
        with npz.open('xb') as stream:np.savez_compressed(stream,**arrays)
        verify_arrays(npz,arrays)
        result.update(status='TRAIN_ONLY_UTILITY_DIAGNOSTIC_COMPLETE',rows=rows,geometry=geometry,normalization=norm,
            array_artifact={'path':cfg['output_npz'],'sha256':_sha(npz),'size_bytes':npz.stat().st_size})
    if any(p.read_bytes()!=b for p,b in snapshots.items()):raise ValueError('config changed during run')
    _exclusive_json(output,{'schema':cfg['schema'],'config':cfg,'result':result,'elapsed_seconds':time.perf_counter()-started,
        'provenance':{'commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            'git_status':subprocess.check_output(['git','status','--short'],text=True),'parent_sha256':tc['parent_sha256'],
            'source_boundary_sha256':base['source_boundary_sha256'],'numpy_version':np.__version__,'torch_version':torch.__version__,
            'configs':{str(p.relative_to(ROOT)):hashlib.sha256(b).hexdigest() for p,b in snapshots.items()},'command':sys.argv}})
    print(json.dumps({'status':result['status'],'output':str(output)}),flush=True);return 0


if __name__=='__main__':raise SystemExit(main())
