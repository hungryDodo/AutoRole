#!/usr/bin/env python3
"""Compare retained predictive paths with consumed development outcomes; no refit."""
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT/'outputs/p1r_indoor/indoor_predictive_convergence_v1.json'
EXPECTED = '035ae74d1f593f4386f2efe2a1663904d36c414e0bbf77b2eceb2dad4ecc1eb4'
OUTPUT = ROOT/'outputs/p1r_indoor/indoor_predictive_field_audit_v1.json'


def field_statistics(paths, truth):
    paths=np.asarray(paths,dtype=float);truth=np.asarray(truth,dtype=float)
    if (paths.ndim!=4 or paths.shape[0]<3 or paths.shape[1:]!=truth.shape
            or not np.isfinite(paths).all() or not np.isfinite(truth).all()):
        raise ValueError('mean-plus-samples and matching finite horizon/node/channel truth required')
    error=paths[0]-truth
    variance=paths[1:].var(axis=0,ddof=1)
    return dict(mean_error=error, squared_error=error**2, sample_variance=variance,
                sample_mean_error=paths[1:].mean(axis=0)-truth)


def main():
    if OUTPUT.exists():raise FileExistsError(OUTPUT)
    started=time.perf_counter();raw=SOURCE.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=EXPECTED:raise ValueError('source changed')
    source=json.loads(raw)
    from autorole.data.indoor_spatial_patterns_loader import load_development_campaign
    from autorole.data.indoor_spatial_gaussian_calibration import split_and_bin
    campaign=load_development_campaign('Sample00')
    if not np.all(np.diff(campaign.local_timestamp_us)==10_000_000):
        raise ValueError('cadence mismatch')
    channels=['temperature_c','humidity_percent']
    norm=source['result']['normalization']
    values=np.stack([split_and_bin(getattr(campaign,c),30)[0] for c in channels],-1)
    values=(values-norm['shared_channel_mean'])/norm['shared_channel_scale']
    seen={};rows=[];truth_windows={}
    for panel,windows in source['result']['panels']['windows'].items():
        roster,arm=panel.split('_direct_')[0].split('_',1)
        for window in windows:
            step=window['step'];paths=np.asarray(window['forecast_paths'])
            if step not in (547,599) or paths.shape!=(17,52,13,2):
                raise ValueError('unplanned window')
            key=(roster,arm,step)
            if key in seen:
                np.testing.assert_array_equal(paths,seen[key]);continue
            seen[key]=paths
            truth=values[step:step+52];truth_windows[str(step)]=truth.tolist()
            stats=field_statistics(paths,truth)
            for lo,hi in [(0,26),(26,52)]:
                for n in range(13):
                    for c,name in enumerate(channels):
                        means={k:float(v[lo:hi,n,c].mean()) for k,v in stats.items()}
                        rows.append(dict(roster=roster,arm=arm,step=step,node=n,channel=name,
                                         horizon_start=lo,horizon_stop=hi,**means))
    if len(seen)!=8 or len(rows)!=416:raise ValueError('incomplete diagnostic')
    elapsed=time.perf_counter()-started
    if elapsed>30:raise RuntimeError('30s diagnostic budget exceeded')
    result=dict(schema='autorole.predictive_field_audit.v1',source=str(SOURCE.relative_to(ROOT)),
                source_sha256=EXPECTED,commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                elapsed_seconds=elapsed,normalization=norm,truth_windows=truth_windows,rows=rows,
                boundary='Consumed Sample00 only; same split/bin/normalization; no fitting or policy run. '
                'Deduplicate identical decoder forecast paths; 8 roster/arm/window combinations are dependent. '
                'Variance from16 draws, mean error from deterministic path, not 90% coverage or a calibration theorem. '
                'All quantities normalized; raw-channel squared units require scale squared. '
                'Truth is retrospective diagnostic evidence, never a planning input.')
    with OUTPUT.open('x') as stream:
        json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(dict(rows=len(rows),elapsed_seconds=elapsed,output=str(OUTPUT))))


if __name__=='__main__':main()
