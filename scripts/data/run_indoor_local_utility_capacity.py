#!/usr/bin/env python3
"""Fixed quadratic capacity diagnostic on retained training-only utility labels."""
import argparse
import json
import os
import subprocess
import sys
import time

from run_indoor_local_student import ROOT
from run_indoor_spatial_received_covariance import _sha, _inside_output, _exclusive_json

CONFIG = ROOT / 'configs/tasks/indoor_local_utility_capacity.yaml'


def quadratic(features):
    import numpy as np
    x = np.asarray(features)
    if x.ndim != 2 or x.shape[1] != 11 or x.dtype.kind not in 'fiu' or not np.isfinite(x).all():
        raise ValueError('finite eleven-column features required')
    x = x.astype(float)
    with np.errstate(over='ignore', invalid='ignore'):
        expanded = np.column_stack([x] + [x[:, i] * x[:, j] for i in range(11) for j in range(i, 11)])
    if not np.isfinite(expanded).all(): raise ValueError('quadratic feature overflow')
    return expanded


def evaluate(x, y, fit_rows, alpha):
    import numpy as np
    from autorole.data.local_risk import fit_signed_utility
    x, y = np.asarray(x), np.asarray(y)
    if y.shape != (len(x),) or not 1 < fit_rows < len(x) or not np.isfinite(y).all():
        raise ValueError('aligned finite targets and temporal split required')
    q = quadratic(x); model = fit_signed_utility(q[:fit_rows], y[:fit_rows], alpha=alpha)
    prediction = model.predict(q)
    train, cal = y[:fit_rows], y[fit_rows:]
    errors = (prediction-y)**2
    outside = (x[fit_rows:] < x[:fit_rows].min(0)) | (x[fit_rows:] > x[:fit_rows].max(0))
    def r2(error, target):
        variance = float(np.var(target))
        return None if variance == 0 else 1 - float(error.mean()) / variance
    return {'model': model.to_dict(), 'coefficients': len(model.weights),
        'fit_mse': float(errors[:fit_rows].mean()), 'calibration_mse': float(errors[fit_rows:].mean()),
        'fit_r2': r2(errors[:fit_rows],train), 'calibration_mean_r2': r2(errors[fit_rows:],cal),
        'outside_fit_range_fraction_by_feature': outside.mean(0).tolist(),
        'outside_fit_range_row_fraction': float(outside.any(1).mean()),
        'calibration_negative_label_mse': float(errors[fit_rows:][cal < 0].mean()) if np.any(cal < 0) else None,
        'calibration_predictions': prediction[fit_rows:].tolist()}


def main(argv=None):
    import yaml
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    args=parser.parse_args(argv);content=CONFIG.read_bytes();cfg=yaml.safe_load(content)
    expected={'id':'indoor_local_utility_capacity_v1','fit_rows':8450,'calibration_rows':2704,
        'degree':2,'ridge_alpha':.001,'maximum_projection_seconds':60,
        'parent_sha256':'2b2e53d88f706ef9dbe5784f36657a8436bed8efae28f9db68818060a078839e',
        'parent_npz_sha256':'403ba6a1ee48c9bac014a645cdc02db3053906a27202368e1832d3a71b4cd78b'}
    if any(cfg.get(k)!=v for k,v in expected.items()):raise ValueError('capacity design changed')
    if not args.run:
        print(json.dumps({'ready':True,'opens_source':False,'writes_output':False}));return 0
    if any(os.environ.get(k)!='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')):
        raise ValueError('single numerical threads required')
    output=_inside_output(ROOT/cfg['output_json'])
    if output.exists():raise FileExistsError(output)
    sys.path.insert(0,str(ROOT/'src'))
    import numpy as np
    started=time.perf_counter()
    # One full-shape synthetic fit covers regression, transforms, metrics and serialization.
    rng=np.random.default_rng(2026091213);x=rng.normal(size=(11154,11));y=rng.normal(size=11154)
    stamp=time.perf_counter();json.dumps(evaluate(x,y,8450,.001),allow_nan=False)
    estimate=1.25*8*(time.perf_counter()-stamp)
    result={'status':'SOURCEFREE_COST_EXCEEDED','projected_seconds':estimate,'native_source_opened':False,'rows':{}}
    if estimate<=cfg['maximum_projection_seconds']:
        if _sha(ROOT/cfg['parent_result'])!=cfg['parent_sha256']:raise ValueError('parent changed')
        parent=json.loads((ROOT/cfg['parent_result']).read_text());path=ROOT/parent['config']['output_npz']
        if _sha(path)!=cfg['parent_npz_sha256']:raise ValueError('parent arrays changed')
        with np.load(path,allow_pickle=False) as arrays:
            for key,row in parent['result']['rows'].items():
                x=arrays[row['features']['array_key']].reshape(-1,11)
                for name,old in row['models'].items():
                    effect=arrays[old['effects']['array_key']];y=effect.mean((2,3)).ravel()
                    if len(y)!=11154 or old['fit_rows']!=8450 or old['calibration_rows']!=2704:
                        raise ValueError('parent split changed')
                    record=evaluate(x,y,8450,cfg['ridge_alpha'])
                    record['baselines']={k:old[k] for k in ('mse','ownrisk_mapped_mse','constant_mse')}
                    record['beats_all']=record['calibration_mse']<min(record['baselines'].values())
                    loss=(np.asarray(record['calibration_predictions'])-y[8450:])**2
                    record['pernode_calibration_mse']=loss.reshape(-1,13).mean(0).tolist()
                    result['rows'][key+'_'+name]=record
        if len(result['rows'])!=8:raise ValueError('incomplete panel set')
        result['status']='QUADRATIC_UTILITY_CAPACITY_COMPLETE'
    if CONFIG.read_bytes()!=content:raise ValueError('config changed during run')
    _exclusive_json(output,{'schema':cfg['schema'],'config':cfg,'result':result,'elapsed_seconds':time.perf_counter()-started,
        'provenance':{'commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            'git_status':subprocess.check_output(['git','status','--short'],text=True),
            'config_sha256':_sha(CONFIG),'numpy_version':np.__version__,'command':sys.argv}})
    print(json.dumps({'status':result['status'],'projected_seconds':estimate,'output':str(output)}));return 0


if __name__=='__main__':raise SystemExit(main())
