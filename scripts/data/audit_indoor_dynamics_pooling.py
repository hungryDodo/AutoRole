#!/usr/bin/env python3
"""Bounded pooled versus per-node dynamics screen; not a paid-receipt policy."""
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import yaml

ROOT=Path(__file__).resolve().parents[2]
CONFIG=ROOT/'configs/tasks/indoor_dynamics_pooling_audit.yaml'


def residuals(values, coefficients):
    values=np.asarray(values,dtype=float);coefficients=np.asarray(coefficients,dtype=float)
    if (values.ndim!=2 or len(values)<4 or not np.isfinite(values).all()
            or coefficients.shape not in ((2,),(values.shape[1],2))
            or not np.isfinite(coefficients).all()):raise ValueError('invalid AR2 inputs')
    coefficients=np.broadcast_to(coefficients,(values.shape[1],2))
    d=np.diff(values,axis=0)
    return d[2:]-coefficients[:,0]*d[1:-1]-coefficients[:,1]*d[:-2]


def main():
    started=time.perf_counter();cfgraw=CONFIG.read_bytes();cfg=yaml.safe_load(cfgraw)
    if cfg['fit_stop']!=495 or cfg['windows']!=[[547,599],[599,651]]:
        raise ValueError('unplanned source boundary')
    output=ROOT/cfg['output']
    if output.exists():raise FileExistsError(output)
    raw=(ROOT/cfg['source']).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=cfg['source_sha256']:raise ValueError('source mismatch')
    source=json.loads(raw)
    from autorole.data.indoor_spatial_patterns_loader import load_development_campaign
    from autorole.data.indoor_spatial_gaussian_calibration import split_and_bin
    from autorole.data.indoor_spatial_shared_temporal import fit_increment_ar_models
    native=load_development_campaign('Sample00');norm=source['result']['normalization']
    rows=[];fits={}
    for c,ch in enumerate(['temperature_c','humidity_percent']):
        x=split_and_bin(getattr(native,ch),30)[0]
        x=(x-norm['shared_channel_mean'][c])/norm['shared_channel_scale'][c]
        fit=fit_increment_ar_models(x[:495]);fits[ch]=fit
        for method in cfg['methods']:
            coeff=fit[method]['coefficients'];e=residuals(x[:495],coeff)
            if method=='shared_ar2':
                np.testing.assert_allclose(e.T@e/len(e),np.asarray(source['result']['panels']['fits'][c]['process_covariance'])[:13,:13])
            for lo,hi in [(3,495)]+[tuple(w) for w in cfg['windows']]:
                errors=residuals(x[lo-3:hi],coeff)
                assert len(errors)==hi-lo
                for n in range(13):rows.append(dict(channel=ch,method=method,node=n,
                    start=lo,stop=hi,count=len(errors),mean_error=float(errors[:,n].mean()),
                    second_moment=float(np.mean(errors[:,n]**2))))
    elapsed=time.perf_counter()-started
    if elapsed>cfg['maximum_seconds']:raise RuntimeError('cost bound exceeded')
    result=dict(schema=cfg['schema'],config=cfg,config_sha256=hashlib.sha256(cfgraw).hexdigest(),
                commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                elapsed_seconds=elapsed,fits=fits,rows=rows)
    with output.open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(dict(rows=len(rows),elapsed_seconds=elapsed,output=str(output))))


if __name__=='__main__':main()
