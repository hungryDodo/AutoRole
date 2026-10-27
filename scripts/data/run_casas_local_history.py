#!/usr/bin/env python3
"""Once-only, day-blocked FIT pilot; each CLI invocation is a bounded stage."""
from __future__ import annotations

import argparse
import hashlib
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import yaml

import audit_casas_compact_wire as source
from autorole.data.casas_context import compile_luts, encoder_features, lut_inputs, receiver_features, simulate_context
from autorole.data.casas_direct import simulate_direct
from autorole.data.casas_wire import build_history
from autorole.models.convex_activity import fit_convex, predict_proba
from autorole.models.int8_linear import accumulate, quantize_head
from autorole.utils.provenance import committed_bytes, file_evidence, repository_state, write_exclusive_json

ROOT = source.ROOT
CONFIG = ROOT / 'configs/tasks/casas_local_history_v1.yaml'
BASE = ROOT / 'outputs/p1r_activity/casas_local_history_v1'
ARMS = ('CUR', 'HIST', 'coarse', 'NULL', 'fifo', 'lifo', 'history_k1', 'full_current', 'full_history')
MODULES = ('scripts/data/run_casas_local_history.py', 'scripts/data/casas_local_c_parity.py',
           'scripts/data/audit_casas_compact_wire.py', 'src/autorole/data/casas_wire.py',
           'src/autorole/data/casas_context.py', 'src/autorole/data/casas_direct.py',
           'src/autorole/models/convex_activity.py', 'src/autorole/models/int8_linear.py',
           'src/autorole/models/casas_node.c', 'src/autorole/utils/provenance.py')


def req(ok, message):
    if not ok:
        raise ValueError(message)


def plain(value):
    if isinstance(value, dict): return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)): return [plain(v) for v in value]
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    return value


def model_read(path):
    value = json.loads(path.read_text())
    for key in ('theta', 'mean', 'std', 'class_weights'):
        value[key] = np.asarray(value[key], np.float64)
    return value


def prior(stage):
    path = BASE / stage / 'result.json'
    value = json.loads(path.read_text())
    req(value['complete'], 'incomplete prior ' + stage)
    req(value['stage'] == stage, 'prior stage identity')
    req(value['provenance']['config_sha256'] == hashlib.sha256(CONFIG.read_bytes()).hexdigest(), 'prior frozen design mismatch')
    req(value['provenance']['module_sha256'] == {p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in MODULES}, 'prior frozen modules mismatch')
    item = yaml.safe_load(CONFIG.read_text())['source']['fit_arrays']
    req(any(Path(b['path']).resolve() == (ROOT/item['path']).resolve() and b['sha256'] == item['sha256'] for b in value['input_bindings']), 'prior source identity')
    for item in value['artifacts']:
        p = Path(item['path'])
        req(p.is_file() and p.stat().st_size == item['size_bytes'] and hashlib.sha256(p.read_bytes()).hexdigest() == item['sha256'], 'changed prior artifact')
    return value, file_evidence(path, purpose='completed frozen pilot stage')


def load():
    head, dirty = repository_state(ROOT)
    raw = committed_bytes(CONFIG, ROOT, head); cfg = yaml.safe_load(raw)
    req(cfg['schema'] == 'autorole.casas.local-history.v1' and cfg['status'] == 'frozen_exploratory_FIT_internal_task_information_pilot', 'frozen pilot status')
    req(cfg['source']['shape'] == [120960, 31] and cfg['source']['classes'] == 11 and
        [cfg['source']['train'][k] for k in ('start_tick', 'end_tick_exclusive')] == [0, 86400] and
        [cfg['source']['assessment'][k] for k in ('start_tick', 'end_tick_exclusive')] == [86400, 120960] and
        cfg['clock']['bin_seconds'] == 10 and cfg['clock']['history_ticks'] == 30 and cfg['encoder']['dimensions'] == 37 and
        cfg['encoder']['bounds'] == [31,31,30,30,1023,1023] and cfg['receiver']['dimensions'] == 806, 'frozen dimensions and clocks')
    req({k: cfg['optimizer'][k] for k in ('basis', 'n_classes', 'ridge', 'maxiter', 'maxfun', 'gtol', 'ftol')} ==
        dict(basis='linear', n_classes=11, ridge=.001, maxiter=300, maxfun=500, gtol=1e-8, ftol=1e-14), 'frozen fitting budget')
    hashes = {p: hashlib.sha256(committed_bytes(ROOT/p, ROOT, head)).hexdigest() for p in MODULES}
    _, bindings = source.authenticate_legacy_reports(cfg['source']['reports'])
    item = cfg['source']['fit_arrays']; path = ROOT/item['path']
    req(not path.is_symlink() and path.resolve().is_relative_to(ROOT) and hashlib.sha256(path.read_bytes()).hexdigest() == item['sha256'], 'FIT binding')
    bindings.append(file_evidence(path, purpose='retained FIT only'))
    return cfg, path, bindings, {'commit': head, 'git_status': dirty.splitlines(), 'config': str(CONFIG.relative_to(ROOT)),
        'config_sha256': hashlib.sha256(raw).hexdigest(), 'module_sha256': hashes, 'argv': sys.argv,
        'python': sys.version, 'numpy': np.__version__}


def arrays(path, split):
    start, end = (0, 86400) if split == 'train' else (86400, 120960)
    with np.load(path, allow_pickle=False) as z:
        on, off = z['on_counts'][start:end], z['off_counts'][start:end]
        y, scored = z['target_ids'][start:end], z['scored_mask'][start:end]
        req(len(z['vocabulary']) == 11, 'fixed vocabulary')
    req(on.shape == off.shape == (end-start, 31) and y.shape == scored.shape == (end-start,), 'source shape')
    req(on.dtype.kind in 'iu' and off.dtype.kind in 'iu' and np.all((on >= 0) & (on <= 65535)) and np.all((off >= 0) & (off <= 65535)) and scored.dtype == bool, 'source domains')
    req(np.all((y[scored] >= 0) & (y[scored] < 11)), 'private labels')
    ticks = np.arange(start, end); mask = np.zeros(on.shape, bool)
    mask[np.arange(len(on)), 2*ticks % 31] = True; mask[np.arange(len(on)), (2*ticks+1) % 31] = True
    return on.astype(np.uint16), off.astype(np.uint16), y, scored, mask, start


def fit(x, y, cfg, out):
    options = {k: cfg['optimizer'][k] for k in ('basis', 'n_classes', 'ridge', 'maxiter', 'maxfun', 'gtol', 'ftol')}
    result = fit_convex(x, y, **options)
    write_exclusive_json(out/'model.json', plain(result))
    req(result['success'] and result['gap_upper_bound'] <= 1e-6, 'frozen optimization certificate failed')
    return result


def encoder(variant):
    report, binding = prior('encoder_' + variant)
    return model_read(BASE/('encoder_'+variant)/'model.json'), binding


def observations(on, off, mask, offset, arm, models, history):
    if arm not in ('CUR', 'HIST', 'coarse', 'NULL'):
        return simulate_direct(on, off, tick_offset=offset, kind=arm), {}
    coords = np.argwhere(mask); codes = np.full(on.shape, 255, np.uint8)
    if arm in ('CUR', 'HIST'):
        model = models[arm]; qhead = quantize_head(model['theta'], n_classes=11)
        qx = lut_inputs(history, coords, compile_luts(model), use_history=arm == 'HIST')
        codes[mask] = np.argmax(accumulate(qhead, qx), axis=1).astype(np.uint8)
    elif arm == 'NULL': codes[mask] = 0
    else:
        def bucket(a): return np.where(a == 0, 0, np.where(a <= 5, 1, np.where(a <= 29, 2, 3)))
        codes[mask] = (bucket(history['age_on'][mask]) | (bucket(history['age_off'][mask]) << 2)).astype(np.uint8)
    sparse = simulate_context(on, off, codes, mask, offset, 'sparse')
    poll = simulate_context(on, off, codes, mask, offset, 'poll')
    for key in ('observed_on', 'observed_off', 'current_known', 'context_cache', 'context_source_age'):
        req(np.array_equal(sparse[key], poll[key]), 'poll/sparse observation mismatch ' + key)
    sparse['tx_bytes_per_tick'] = np.bincount(sparse['coords'][:, 0], weights=np.diff(sparse['offsets']), minlength=len(on)).astype(np.uint32)
    sparse['codes'] = codes
    return sparse, {'poll_sparse_observations_exact': True, 'poll_reports': len(poll['coords']), 'poll_TX_bytes': len(poll['streams'])}


def feature_digest(obs, model=None):
    digest = hashlib.sha256(); probabilities = []
    for start in range(0, len(obs['observed_on']), 512):
        x = receiver_features(obs, np.arange(start, min(start+512, len(obs['observed_on']))))
        digest.update(x.astype('<f8', copy=False).tobytes())
        if model is not None: probabilities.append(predict_proba(model, x))
    return digest.hexdigest(), None if model is None else np.vstack(probabilities)


def retain_trace(out, obs, filename='trace.npz'):
    keep = {k: v for k, v in obs.items() if isinstance(v, np.ndarray) and k not in ('observed_counts',)}
    blob = obs.get('streams', obs.get('stream_bytes', b''))
    keep['wire'] = np.frombuffer(blob, np.uint8)
    np.savez_compressed(out/filename, **keep)
    # Non-array diagnostics retain queue expirations and declared semantics.
    return {k: plain(v) for k, v in obs.items() if not isinstance(v, (np.ndarray, bytes))}


def metrics(y, probabilities):
    pred = probabilities.argmax(1); cm = np.bincount(11*y.astype(int)+pred, minlength=121).reshape(11, 11)
    den = cm.sum(0)+cm.sum(1); f1 = np.divide(2*np.diag(cm), den, out=np.zeros(11), where=den > 0)
    return {'macroF1': float(f1.mean()), 'NLL_nats_per_onset': float(-np.log(np.maximum(probabilities[np.arange(len(y)), y], 1e-300)).mean()),
            'confusion': cm.tolist(), 'onsets': len(y)}


def costs(on, off, obs, arm, models):
    tx = np.asarray(obs['tx_bytes_per_tick']); nn = 2*len(on) if arm in ('CUR', 'HIST') else 0
    return {'all_tick_count': len(on), 'all_node_counter_updates': int(on.size), 'PIR_record_events': int(on.sum(dtype=np.uint64)+off.sum(dtype=np.uint64)),
        'own_history_updates': int(on.size), 'own_history_scalar_proxy': int(20*on.size), 'local_NN_calls': nn, 'local_NN_MACs': nn*407,
        'TX_bytes': int(tx.sum()), 'RX_bytes': int(tx.sum()), 'reports': len(obs['coords']), 'B12_overflows': int((tx > 12).sum()), 'max_bytes_per_tick': int(tx.max()),
        'all_tick_readout_MACs': len(on)*806*11, 'readout_parameter_bytes_float64': (807*11+2*806)*8,
        'shared_local_provisioned_bytes_per_node': 407+44+2236 if nn else 0, 'own_history_array_bytes_per_node': 135,
        'persistent_capacity_allowance_bytes_per_node': 247, 'queue_array_bytes_per_node': 247 if arm in ('fifo', 'lifo') else 0,
        'scope': 'logical counts and array payload only; all31 history paid; no sensing savings or physical measurement'}


def execute(stage, arm, path, cfg, out, bindings):
    if stage == 'prepare':
        on, off, y, scored, _, _ = arrays(path, 'train'); counts = np.bincount(y[scored], minlength=11)
        return {'train_class_onsets': counts.tolist(), 'train_onsets': int(scored.sum()), 'coverage_eligible': bool(np.all(counts > 0)),
                'assessment_outcomes_scored': False, 'stop_if_ineligible': True}
    support, edge = prior('prepare'); bindings.append(edge); req(support['coverage_eligible'], 'training coverage failed; no resplit')
    if stage == 'encoder':
        on, off, y, scored, mask, offset = arrays(path, 'train'); history = build_history(on, off)
        coords = np.argwhere(np.broadcast_to(scored[:, None], on.shape)); x = encoder_features(history, coords, arm == 'HIST')
        m = fit(x, y[coords[:, 0]], cfg, out)
        q = quantize_head(m['theta'], n_classes=11); np.savez_compressed(out/'runtime.npz', W=q['W'], bias=q['bias'], **{'lut_'+str(i): t for i, t in enumerate(compile_luts(m))})
        return {'train_rows': len(x), 'class_counts_replicated31': np.bincount(y[coords[:, 0]], minlength=11).tolist(),
                'gap_upper_bound': m['gap_upper_bound'], 'success': m['success'], 'assessment_outcomes_scored': False}
    models = {}
    for name in ('CUR', 'HIST'):
        models[name], edge = encoder(name); bindings.append(edge)
    if stage == 'parity':
        for name in ARMS: _, edge = prior('receiver_'+name); bindings.append(edge)
        from casas_local_c_parity import verify
        on, off, _, _, mask, offset = arrays(path, 'assessment'); h = build_history(on, off)
        return verify(models[arm], quantize_head(models[arm]['theta'], n_classes=11), on, off, h, mask, offset, arm == 'HIST', out)
    if stage in ('receiver', 'assess'):
        if stage == 'assess':
            for name in ARMS: _, edge = prior('receiver_'+name); bindings.append(edge)
            for name in ('CUR', 'HIST'): _, edge = prior('parity_'+name); bindings.append(edge)
        on, off, y, scored, mask, offset = arrays(path, 'train' if stage == 'receiver' else 'assessment'); h = build_history(on, off)
        obs, extra = observations(on, off, mask, offset, arm, models, h)
        selected = np.flatnonzero(scored); x = receiver_features(obs, selected)
        if stage == 'receiver':
            m = fit(x, y[scored], cfg, out)
            digest, _ = feature_digest(obs); report = {'gap_upper_bound': m['gap_upper_bound'], 'success': m['success']}
        else:
            m = model_read(BASE/('receiver_'+arm)/'model.json'); digest, p = feature_digest(obs, m)
            np.savez_compressed(out/'predictions.npz', probabilities=p, scored_mask=scored, target_ids_private=y)
            report = {'metrics': metrics(y[scored], p[scored]), 'days': [metrics(y[i:i+8640][scored[i:i+8640]], p[i:i+8640][scored[i:i+8640]]) for i in range(0, len(on), 8640)]}
            if arm in ('CUR', 'HIST'):
                coords = np.argwhere(np.broadcast_to(scored[:, None], on.shape)); q = quantize_head(models[arm]['theta'], n_classes=11)
                ip = accumulate(q, lut_inputs(h, coords, compile_luts(models[arm]), arm == 'HIST')).argmax(1).reshape(-1, 31)
                fp = predict_proba(models[arm], encoder_features(h, coords, arm == 'HIST')).argmax(1).reshape(-1, 31)
                def local(v):
                    return np.mean([metrics(y[scored], np.eye(11)[v[:, n]])['macroF1'] for n in range(31)])
                a, b = float(local(fp)), float(local(ip)); report['local_quantization'] = {'mean_node_macroF1_float': a, 'mean_node_macroF1_int8': b, 'float_minus_int8': a-b, 'loss_le_0_01': bool(a-b <= .01)}
            if arm in ('CUR', 'NULL'):
                raw = simulate_direct(on, off, tick_offset=offset, kind='raw_k2')
                if arm == 'CUR':
                    # A current-only NN can be compiled into the receiver using paid raw inputs.
                    legal = build_history(raw['observed_on'], raw['observed_off'])
                    twin, _ = observations(raw['observed_on'], raw['observed_off'], mask, offset, arm, models, legal)
                else: twin = raw
                td, tp = feature_digest(twin, m); req(td == digest and np.array_equal(tp, p), 'compiled raw twin mismatch')
                report['compiled_original_raw_twin'] = {'all_features_and_probabilities_exact': True, 'TX_bytes': int(raw['tx_bytes_per_tick'].sum()),
                    'B12_overflows': int((raw['tx_bytes_per_tick'] > 12).sum()), 'receiver_extra_NN_calls': 2*len(on) if arm == 'CUR' else 0,
                    'receiver_extra_NN_MACs': 2*len(on)*407 if arm == 'CUR' else 0, 'receiver_extra_model_LUT_bytes': 2687 if arm == 'CUR' else 0}
                retain_trace(out, raw, 'compiled_raw.npz')
        report.update(extra, trace_diagnostics=retain_trace(out, obs), all_tick_feature_sha256=digest, costs=costs(on, off, obs, arm, models))
        return report
    raise ValueError('unknown stage')


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('stage', choices=('prepare', 'encoder', 'receiver', 'parity', 'assess')); parser.add_argument('--arm', choices=ARMS)
    args = parser.parse_args(); name = args.stage if args.stage == 'prepare' else args.stage+'_'+str(args.arm)
    req((args.stage == 'prepare') == (args.arm is None), 'stage arm required')
    req(args.stage not in ('encoder', 'parity') or args.arm in ('CUR', 'HIST'), 'encoder or parity requires CUR/HIST')
    source.sources.headers.metadata.archive.establish_resources(); gate = source.sources.headers.metadata.archive.resource_gate()
    cfg, path, bindings, prov = load(); out = BASE/name; req(not out.exists(), 'append-only stage exists'); out.mkdir(parents=True)
    start = time.monotonic(); report = {'schema': 'autorole.casas.local-history-result.v1', 'complete': False, 'stage': name,
        'resources': gate, 'provenance': prov, 'input_bindings': bindings, 'DEV_otherhomes_GET_hardware': False}
    try: report.update(execute(args.stage, args.arm, path, cfg, out, bindings), complete=True)
    except Exception as error: report['terminal_error'] = type(error).__name__+': '+str(error)
    report.update(elapsed_seconds=time.monotonic()-start, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        artifacts=[file_evidence(p, purpose='frozen pilot artifact') for p in sorted(out.iterdir()) if p.is_file()])
    if report['elapsed_seconds'] > 25: report.update(complete=False, terminal_error='StageBudgetExceeded')
    req(sum(p.stat().st_size for p in out.iterdir())+len(json.dumps(plain(report))) <= 8<<20, 'retained stage output cap')
    write_exclusive_json(out/'result.json', plain(report)); print(json.dumps({k: report.get(k) for k in ('stage', 'complete', 'terminal_error', 'elapsed_seconds', 'train_class_onsets', 'metrics')}))
    return 0 if report['complete'] else 1


if __name__ == '__main__': raise SystemExit(main())
