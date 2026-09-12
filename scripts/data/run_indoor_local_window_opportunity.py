#!/usr/bin/env python3
"""Offline unilateral window timing opportunity; never a causal teacher."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

from run_indoor_local_timing import ROOT, load_config as load_timing, schedules
from run_indoor_local_student_validation import restore_models
from run_indoor_spatial_received_covariance import _sha, _inside_output, _exclusive_json

CONFIG = ROOT / 'configs/tasks/indoor_local_window_opportunity.yaml'


def cost_probe_geometry(parent, cfg):
    import numpy as np
    from autorole.data.indoor_spatial_finitehop import geometry_connected_radius
    choice = cfg.get('sourcefree_geometry', 'complete_graph')
    if choice == 'complete_graph':
        return geometry_connected_radius(np.eye(13))
    if choice != 'retained_parent': raise ValueError('unknown cost-probe geometry')
    frozen = parent['result']['geometry']
    mesh, geometry = geometry_connected_radius(np.asarray(frozen['physical_positions'], float))
    if geometry != frozen: raise ValueError('cost-probe geometry differs from frozen parent')
    return mesh, geometry


def load_config():
    import yaml
    content = CONFIG.read_bytes(); cfg = yaml.safe_load(content)
    expected = dict(id='indoor_local_window_opportunity_v1', segment_start=1718,
                    segment_steps=105, cycles=[1, 2], window_width=3, horizon=8,
                    maximum_projection_seconds=600)
    if any(cfg.get(k) != v for k, v in expected.items()):
        raise ValueError('window opportunity design changed')
    tc, pc, base, snapshots = load_timing(); snapshots[CONFIG] = content
    return cfg, tc, pc, base, snapshots


def collect(values, actions, graph, predict_batch, cfg, *, include_features=False, retain_losses=True):
    import numpy as np
    from autorole.data.local_receipt_history import LocalReceiptHistory
    from autorole.data.local_action_utility import window_timing_losses
    from autorole.data.local_risk import risk_features
    steps, nodes, channels = values.shape
    histories = [LocalReceiptHistory(channels, nodes - 1) for _ in range(nodes)]
    rows = []
    for t in range(steps):
        if t > 0 and (t - 1) // 26 in cfg['cycles']:
            for actor in np.flatnonzero(actions[t]):
                width = min(cfg['window_width'], 26 - (t - 1) % 26)
                stop = t + cfg['horizon']
                if stop > steps: raise ValueError('incomplete diagnostic horizon')
                # Capture the actual actor's past before evaluating any outcome branch.
                features = (risk_features(histories[int(actor)].decision_view(t)).tolist()
                            if include_features else None)
                loss = window_timing_losses(histories, t, values[t:stop],
                    actions[t:stop], graph, int(actor), width, predict_batch)
                cumulative = loss.mean((1, 2, 3)); first = loss[:, 0].mean((1, 2))
                rows.append(dict(step=t, actor=int(actor), width=width,
                    losses=loss.tolist(), cumulative_mse=cumulative.tolist(),
                    best_offset=int(cumulative.argmin()), instantaneous_offset=int(first.argmin()),
                    absolute_gain=float(cumulative[0] - cumulative.min())))
                if include_features: rows[-1]['features'] = features
                if not retain_losses: del rows[-1]['losses']
        for receiver, history in enumerate(histories):
            history.advance(t, values[t, receiver] if actions[t, receiver] else None,
                [(int(s), values[t, s]) for s in np.flatnonzero(graph[receiver] & actions[t])])
    baseline = np.array([r['cumulative_mse'][0] for r in rows])
    gain = np.array([r['absolute_gain'] for r in rows])
    if not len(rows) or not np.isfinite(baseline).all() or baseline.mean() <= 0:
        raise ValueError('nonpositive or missing baseline')
    return dict(windows=rows, count=len(rows), baseline_mean=float(baseline.mean()),
        mean_absolute_gain=float(gain.mean()), relative_gain_percent=float(100*gain.mean()/baseline.mean()),
        instantaneous_disagreement_count=sum(r['best_offset'] != r['instantaneous_offset'] for r in rows))


def panel(values, graph, models, cfg, tc, pc):
    import numpy as np
    import torch
    from autorole.data.local_set_decoder import snapshot_batch
    graph = np.array([[sender != receiver and sender in graph.nodes_within_hops(receiver, 1)
                       for sender in range(13)] for receiver in range(13)], dtype=bool)
    result = {}
    for seed in pc['roster_seeds']:
        actions = schedules(len(values), seed, pc, tc)['periodic_staggered']
        for name, model in models.items():
            if '_peer_' not in name: continue
            def predict(rows):
                with torch.no_grad(): return model(snapshot_batch(rows, 2, 12))[0].numpy()
            result[f'{seed}_{name}'] = collect(values, actions, graph, predict, cfg)
            if result[f'{seed}_{name}']['count'] != 156:
                raise ValueError('sampled window count changed')
    if len(result) != 4: raise ValueError('four frozen panels required')
    return result


def main(argv=None, *, design_loader=load_config, evaluator=panel, finalize=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allow-source-check', action='store_true')
    args = parser.parse_args(argv); cfg, tc, pc, base, snapshots = design_loader()
    if not args.allow_source_check:
        print(json.dumps(dict(ready=True, opens_source=False, writes_output=False))); return 0
    if any(os.environ.get(k) != '1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')):
        raise ValueError('single numerical threads required')
    output = _inside_output(ROOT / cfg['output_json'])
    if output.exists(): raise FileExistsError(output)
    for path, digest in [(tc['parent_result'], tc['parent_sha256']),
                         (base['source_boundary'], base['source_boundary_sha256'])]:
        if _sha(ROOT/path) != digest: raise ValueError('parent/source boundary changed')
    parent = json.loads((ROOT/tc['parent_result']).read_text())
    if parent['config'] != pc: raise ValueError('decoder config changed')
    sys.path.insert(0, str(ROOT/'src'))
    import numpy as np
    import torch
    from autorole.data.indoor_spatial_finitehop import geometry_connected_radius
    started = time.perf_counter(); models = restore_models(parent)
    graph, probe_geometry = cost_probe_geometry(parent, cfg)
    values = np.random.default_rng(2026091213).normal(size=(105, 13, 2))
    probe_cfg = dict(cfg, cycles=cfg.get('sourcefree_cycles', cfg['cycles']))
    # Complete one fit cycle, including its truncated width-two window, before
    # the horizon embargo. This is a synthetic cost probe, not the native split.
    if finalize is not None: probe_cfg['fit_cut'] = 60
    stamp = time.perf_counter(); probe = evaluator(values, graph, models, probe_cfg, tc, pc)
    if finalize is not None: probe = finalize(probe, probe_cfg)
    json.dumps(probe, allow_nan=False)
    estimate = (1.5 * (time.perf_counter() - stamp) * len(cfg['cycles']) / len(probe_cfg['cycles'])
                * cfg.get('sourcefree_to_native_multiplier', 1))
    print(json.dumps(dict(stage='sourcefree_cost', projected_seconds=estimate)), flush=True)
    result = dict(status='SOURCEFREE_COST_EXCEEDED', projected_seconds=estimate,
                  decoder_training=False, held_opened=False, panels={})
    if cfg.get('sourcefree_geometry') == 'retained_parent':
        result['sourcefree_geometry'] = probe_geometry
    if estimate <= cfg['maximum_projection_seconds']:
        from autorole.data.indoor_spatial_patterns_loader import load_development_campaign
        from autorole.data.indoor_spatial_gaussian_calibration import split_and_bin
        source = load_development_campaign('Sample00')
        if not np.all(np.diff(source.local_timestamp_us) == 10_000_000): raise ValueError('cadence changed')
        graph, geometry = geometry_connected_radius(source.positions_m)
        if geometry != parent['result']['geometry']: raise ValueError('geometry changed')
        raw = np.stack([split_and_bin(getattr(source, n), 30)[0] for n in pc['channels']], -1)
        segment = raw[cfg['segment_start']:cfg['segment_start']+cfg['segment_steps']]
        if len(segment) != cfg['segment_steps']: raise ValueError('segment incomplete')
        norm = parent['result']['normalization']
        values = (segment - norm['shared_channel_mean']) / norm['shared_channel_scale']
        result.update(status=cfg.get('completion_status', 'OFFLINE_WINDOW_OPPORTUNITY_COMPLETE'), geometry=geometry, normalization=norm,
                      panels=evaluator(values, graph, models, cfg, tc, pc))
        if finalize is not None:
            result['prediction'] = finalize(result['panels'], cfg)
            result['status'] = cfg.get('prediction_completion_status', 'LOCAL_WINDOW_PREDICTION_COMPLETE')
    if any(p.read_bytes() != b for p,b in snapshots.items()): raise ValueError('config changed during run')
    _exclusive_json(output, dict(schema=cfg['schema'], config=cfg, result=result,
        elapsed_seconds=time.perf_counter()-started, provenance=dict(
            commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            git_status=subprocess.check_output(['git','status','--short'],text=True),
            numpy_version=np.__version__, torch_version=torch.__version__, command=sys.argv,
            configs={str(p.relative_to(ROOT)):hashlib.sha256(b).hexdigest() for p,b in snapshots.items()})))
    print(json.dumps(dict(status=result['status'], output=str(output))), flush=True)
    return 0


if __name__ == '__main__': raise SystemExit(main())
