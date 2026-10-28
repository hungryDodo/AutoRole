#!/usr/bin/env python3
"""One-round, train-only distillation from a frozen fused task decoder."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import resource
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import yaml

import run_casas_local_history as pilot
from autorole.data.casas_context import compile_luts, encoder_features, lut_inputs, receiver_features
from autorole.data.casas_wire import build_history
from autorole.models.convex_activity import predict_proba
from autorole.models.int8_linear import accumulate, quantize_head
from autorole.models.soft_code import fit_soft
from autorole.utils.provenance import committed_bytes, file_evidence, repository_state, write_exclusive_json

ROOT = pilot.ROOT
BASE = ROOT / 'outputs/p1r_activity/casas_decoder_utility_v1'
CONFIG = ROOT / 'configs/tasks/casas_decoder_utility_v1.yaml'
MODULES = ('scripts/data/run_casas_decoder_utility.py', 'src/autorole/models/soft_code.py',
           *pilot.MODULES)
ARMS = ('HIST', 'CUR')
OBJECTIVES = ('aligned_hard_class', 'decoder_utility_soft')
OBS_KEYS = ('observed_on', 'observed_off', 'current_known', 'context_cache', 'context_source_age',
            'history_age_on', 'history_age_off', 'history_rolling_on', 'history_rolling_off',
            'history_known_fraction', 'history_source_age')


def req(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cfgload():
    head, dirty = repository_state(ROOT)
    raw = committed_bytes(CONFIG, ROOT, head)
    cfg = yaml.safe_load(raw)
    req(cfg['schema'] == 'autorole.casas.decoder-utility.v1' and
        cfg['status'] == 'frozen_exploratory_train_only_one_round_feasibility' and
        cfg['source']['train_ticks'] == [0, 86400] and cfg['source']['classes'] == 11 and
        cfg['source']['nodes'] == 31 and cfg['source']['history_ticks'] == 30 and
        cfg['teacher']['temperature'] == 1.0 and cfg['teacher']['rounds'] == 1 and
        cfg['training']['arms'] == list(ARMS) and cfg['training']['objectives'] == list(OBJECTIVES) and
        cfg['training']['optimizer'] == dict(ridge=.001, maxiter=300, maxfun=500, gtol=1e-8, ftol=1e-14),
        'frozen utility protocol')
    hashes = {p: hashlib.sha256(committed_bytes(ROOT/p, ROOT, head)).hexdigest() for p in MODULES}
    return cfg, {'commit': head, 'git_status': dirty.splitlines(), 'config_sha256': sha(CONFIG),
                 'module_sha256': hashes, 'argv': sys.argv, 'python': sys.version, 'numpy': np.__version__}


def prior(name, bindings):
    path = BASE/name/'result.json'
    report = json.loads(path.read_text())
    req(report.get('complete') is True and report.get('stage') == name and
        report['provenance']['config_sha256'] == sha(CONFIG) and
        report['provenance']['module_sha256'] == {p: sha(ROOT/p) for p in MODULES}, 'changed prior stage')
    for item in report['artifacts']:
        p = Path(item['path'])
        req(p.is_file() and p.stat().st_size == item['size_bytes'] and sha(p) == item['sha256'], 'changed artifact')
    bindings.append(file_evidence(path, purpose='complete utility stage '+name))
    return report


def interval(path, key, tail):
    """Stream only the first ten FIT days of an authenticated numeric member."""
    with zipfile.ZipFile(path) as archive, archive.open(key+'.npy') as stream:
        req(stream.read(6) == b'\x93NUMPY', 'NPY magic')
        version = tuple(stream.read(2))
        req(version in ((1, 0), (2, 0)), 'NPY version')
        length = int.from_bytes(stream.read(2 if version == (1, 0) else 4), 'little')
        req(0 < length < 65536, 'NPY header cap')
        header = ast.literal_eval(stream.read(length).decode('latin1'))
        dtype = np.dtype(header['descr'])
        req(header['shape'] == (120960, *tail) and header['fortran_order'] is False and
            not dtype.hasobject and dtype.kind in 'iub', 'numeric source header')
        shape = (86400, *tail)
        count = int(np.prod(shape))*dtype.itemsize
        raw = stream.read(count)
        req(len(raw) == count, 'source truncated')
    return np.frombuffer(raw, dtype=dtype).reshape(shape).copy()


def latest_sources(ticks):
    """Closed-form previous query for the two public cyclic residues per node."""
    ticks = np.asarray(ticks)
    req(ticks.ndim == 1 and ticks.dtype.kind in 'iu' and np.all((ticks >= 0) & (ticks < 86400)), 'scene ticks')
    ticks = ticks.astype(np.int64)
    nodes = np.arange(31)
    residues = (16*nodes % 31, 16*(nodes-1) % 31)
    return np.maximum(*(ticks[:, None] - (ticks[:, None]-r) % 31 for r in residues))


def log_probs(logits):
    shifted = logits-logits.max(axis=-1, keepdims=True)
    return shifted-np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


def decoder_logits(model, features):
    return np.c_[np.clip((features-model['mean'])/model['std'], -6, 6)/6,
                 np.ones(len(features))] @ model['theta']


def replace_codes(features, cache):
    out = features.copy().reshape(-1, 31, 26)
    req(cache.shape == out.shape[:2] and np.all((cache <= 10) | (cache == 255)), 'C11 cache')
    out[:, :, 10:] = 0
    for c in range(11):
        out[:, :, 10+c] = cache == c
    return out.reshape(-1, 806)


def teacher_targets(model, features, labels, scene_rows, node_rows):
    """Exact one-node interventions through the frozen scaler, including clipping."""
    logits = decoder_logits(model, features)
    qlog = np.empty((len(scene_rows), 11), np.float64)
    for node in range(31):
        chosen = np.flatnonzero(node_rows == node)
        if not len(chosen):
            continue
        rows = scene_rows[chosen]
        columns = node*26+10+np.arange(16)
        old = features[rows[:, None], columns]
        mean, std = model['mean'][columns], model['std'][columns]
        before = np.clip((old-mean)/std, -6, 6)/6
        replacement = np.zeros((11, 16), np.float64)
        replacement[np.arange(11), np.arange(11)] = 1
        after = np.clip((replacement-mean)/std, -6, 6)/6
        changed = logits[rows, None, :] + (after[None, :, :]-before[:, None, :]) @ model['theta'][columns]
        lp = log_probs(changed)
        qlog[chosen] = lp[np.arange(len(rows))[:, None], np.arange(11)[None, :], labels[rows, None]]
    return np.exp(log_probs(qlog))


def prepare(cfg, out, bindings, arm):
    teacher_report, edge = pilot.prior('receiver_'+arm)
    bindings.append(edge)
    model_path = pilot.BASE/('receiver_'+arm)/'model.json'
    model = pilot.model_read(model_path)
    req(model['success'] and model['gap_upper_bound'] <= 1e-6, 'uncertified teacher')
    bindings.append(file_evidence(model_path, purpose='frozen original task decoder'))
    path = ROOT/cfg['source']['path']
    req(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(ROOT) and
        sha(path) == cfg['source']['sha256'], 'source identity')
    bindings.append(file_evidence(path, purpose='first10days numeric intervals only'))
    on, off = (interval(path, key, (31,)) for key in ('on_counts', 'off_counts'))
    y, scored = (interval(path, key, ()) for key in ('target_ids', 'scored_mask'))
    req(on.shape == off.shape == (86400, 31) and np.all((on >= 0) & (on <= 65535)) and
        np.all((off >= 0) & (off <= 65535)) and scored.dtype == bool and
        int(scored.sum()) == 350 and np.all((y[scored] >= 0) & (y[scored] < 11)), 'source domains')
    scenes = np.flatnonzero(scored)
    labels = y[scored].astype(np.int64)
    tracepath = pilot.BASE/('receiver_'+arm)/'trace.npz'
    bindings.append(file_evidence(tracepath, purpose='authenticated original train observations'))
    with np.load(tracepath, allow_pickle=False) as z:
        obs = {k: z[k][scenes].copy() for k in OBS_KEYS if k in z.files}
    features = receiver_features(obs)
    source = latest_sources(scenes)
    valid = source >= 0
    req(np.array_equal(valid, obs['context_cache'] != 255), 'cache initialized source mismatch')
    age = np.minimum(scenes[:, None]-source, 30)
    req(np.array_equal(np.where(valid, age, 30), obs['context_source_age']), 'source age mismatch')
    sr, nr = np.nonzero(valid)
    coords = np.column_stack((source[valid], nr)).astype(np.int64)
    history = build_history(on.astype(np.uint16), off.astype(np.uint16))
    X = encoder_features(history, coords, arm == 'HIST')
    # Authenticate that each teacher code really came from the aligned own source.
    old, encoder_edge = pilot.encoder(arm)
    bindings.append(encoder_edge)
    oldcode = accumulate(quantize_head(old['theta'], n_classes=11),
                         lut_inputs(history, coords, compile_luts(old), arm == 'HIST')).argmax(1)
    req(np.array_equal(oldcode, obs['context_cache'][valid]), 'actual cached-source encoder mismatch')
    q = teacher_targets(model, features, labels, sr, nr)
    class_counts = np.bincount(labels, minlength=11)
    req(np.all(class_counts > 0), 'fixed vocabulary coverage')
    scene_weights = len(labels)/(11*class_counts[labels])
    weights = scene_weights[sr].copy()
    weights /= weights.mean()
    np.savez_compressed(out/'training.npz', X=X, soft_targets=q, row_weights=weights,
                        source_coords=coords, scene_rows=sr, node_rows=nr, source_ticks=source,
                        scene_ticks=scenes, labels_private=labels, scene_weights=scene_weights,
                        original_features=features, original_cache=obs['context_cache'])
    return {'arm': arm, 'rows': len(X), 'scenes': len(scenes), 'uninitialized_rows': int((~valid).sum()),
            'teacher_sha256': sha(model_path), 'source_clock_cache_codes_exact': True,
            'target_mean_entropy_nats': float(-np.mean(np.sum(q*np.log(np.maximum(q, 1e-300)), axis=1))),
            'target_argmax_histogram': np.bincount(q.argmax(1), minlength=11).tolist(),
            'teacher_source_fields': 'authenticated610receiver_'+arm+'/model.json and trace.npz',
            'costs': {'teacher_counterfactual_alternatives': int(len(X)*11),
                      'teacher_fused_classes': 11, 'teacher_replaced_features': 16,
                      'source_history_node_updates': 86400*31}, 'assessment_opened': False}


def fit(cfg, out, bindings, arm, objective):
    prior('prepare_'+arm, bindings)
    with np.load(BASE/('prepare_'+arm)/'training.npz', allow_pickle=False) as z:
        X, weights = z['X'], z['row_weights']
        targets = z['soft_targets'] if objective == 'decoder_utility_soft' else np.eye(11)[z['labels_private'][z['scene_rows']]]
    result = fit_soft(X, targets, weights, **cfg['training']['optimizer'])
    write_exclusive_json(out/'model.json', pilot.plain(result))
    req(result['success'] and result['gap_upper_bound'] <= 1e-6, 'student optimization certificate')
    q = quantize_head(result['theta'], n_classes=11)
    np.savez_compressed(out/'runtime.npz', W=q['W'], bias=q['bias'],
                        **{'lut_'+str(i): a for i, a in enumerate(compile_luts(result))})
    return {'arm': arm, 'objective': objective, 'success': result['success'],
            'gap_upper_bound': result['gap_upper_bound'], 'rows': len(X), 'assessment_opened': False}


def from_feature_int8(model, X):
    tables = compile_luts(model)
    bounds = (31, 31, 30, 30, 1023, 1023)
    values = np.empty(X.shape, np.int8)
    for j, bound in enumerate(bounds):
        index = np.rint(X[:, j]*bound).astype(int)
        req(np.all((index >= 0) & (index <= bound)), 'feature domain')
        values[:, j] = tables[j][index]
    for j in range(6, 37):
        values[:, j] = tables[j][X[:, j].astype(int)]
    return accumulate(quantize_head(model['theta'], n_classes=11), values).argmax(1).astype(np.uint8)


def evaluate(cfg, out, bindings, arm):
    prior('prepare_'+arm, bindings)
    teacher_report, edge = pilot.prior('receiver_'+arm)
    bindings.append(edge)
    teacher = pilot.model_read(pilot.BASE/('receiver_'+arm)/'model.json')
    with np.load(BASE/('prepare_'+arm)/'training.npz', allow_pickle=False) as z:
        data = {k: z[k].copy() for k in z.files}
    X, y, weights = data['X'], data['labels_private'], data['scene_weights']
    valid = data['source_ticks'] >= 0
    scores, predictions = {}, {}
    caches = {'original': data['original_cache']}
    scalers = []
    for objective in OBJECTIVES:
        name = 'fit_'+arm+'_'+objective
        prior(name, bindings)
        model = json.loads((BASE/name/'model.json').read_text())
        for k in ('theta', 'mean', 'std'):
            model[k] = np.asarray(model[k], np.float64)
        scalers.append((model['mean'], model['std']))
        for kind, code in [('float', predict_proba(model, X).argmax(1).astype(np.uint8)),
                           ('int8', from_feature_int8(model, X))]:
            cache = data['original_cache'].copy()
            cache[valid] = code
            key = objective+'_'+kind
            caches[key] = cache
    req(all(np.array_equal(a, b) for a, b in zip(*scalers)), 'hard soft scaler mismatch')
    features = data['original_features']
    base_lp = log_probs(decoder_logits(teacher, features))
    sr = data['scene_rows']
    old_code = data['original_cache'][valid]
    logq = np.log(np.maximum(data['soft_targets'], 1e-300))
    for name, cache in caches.items():
        changed = replace_codes(features, cache)
        req(np.array_equal(changed.reshape(-1, 31, 26)[:, :, :10], features.reshape(-1, 31, 26)[:, :, :10]), 'changed noncode features')
        req(np.array_equal(cache[~valid], data['original_cache'][~valid]), 'uninitialized changed')
        lp = log_probs(decoder_logits(teacher, changed))
        nll = -lp[np.arange(len(y)), y]
        selected_code = cache[valid]
        one_nll = (-base_lp[sr, y[sr]] + logq[np.arange(len(sr)), old_code] -
                   logq[np.arange(len(sr)), selected_code])
        scores[name] = {'joint_classbalanced_NLL_nats_per_training_onset': float(np.mean(weights*nll)),
                        'joint_unweighted_NLL_nats_per_training_onset': float(nll.mean()),
                        'single_node_replacement_classbalanced_NLL_nats_per_valid_row': float(np.mean(data['row_weights']*one_nll))}
        predictions[name] = lp
    original = scores['original']['joint_classbalanced_NLL_nats_per_training_onset']
    hard = scores['aligned_hard_class_int8']['joint_classbalanced_NLL_nats_per_training_onset']
    utility = scores['decoder_utility_soft_int8']['joint_classbalanced_NLL_nats_per_training_onset']
    positive = bool(utility <= hard-.01 and utility <= original-.01)
    np.savez_compressed(out/'joint_predictions.npz', **predictions, **{k+'_cache': v for k, v in caches.items()})
    return {'arm': arm, 'scores': scores, 'HIST_primary_gate' if arm == 'HIST' else 'CUR_descriptive_same_contrast': positive,
            'utility_minus_hard_nats': utility-hard, 'utility_minus_original_nats': utility-original,
            'all_noncode_features_uninitialized_entries_and_hard_soft_scalers_exact': True,
            'costs': {'shared_local_provisioned_bytes_per_node': 407+44+2236,
                      'local_MACs_per_call_excluding_bias': 37*11,
                      'possible_deployment_calls_per_tick': 2,
                      'scope': 'logical deployment proxies only; no all-tick execution C proof or physical cost measurement in this train-only probe'},
            'interpretation': 'train-only frozen-teacher simultaneous-code surrogate; no assessment or generalization',
            'assessment_opened': False}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage', choices=('prepare', 'fit', 'evaluate'))
    ap.add_argument('--arm', choices=ARMS, required=True)
    ap.add_argument('--objective', choices=OBJECTIVES)
    args = ap.parse_args()
    req((args.stage == 'fit') == (args.objective is not None), 'objective required only for fit')
    pilot.source.sources.headers.metadata.archive.establish_resources()
    gate = pilot.source.sources.headers.metadata.archive.resource_gate()
    cfg, prov = cfgload()
    name = args.stage+'_'+args.arm+('_'+args.objective if args.objective else '')
    out = BASE/name
    req(not out.exists(), 'append-only stage exists')
    out.mkdir(parents=True)
    bindings = []
    started = time.monotonic()
    report = {'schema': 'autorole.casas.decoder-utility-result.v1', 'stage': name, 'complete': False,
              'provenance': prov, 'resources': gate, 'input_bindings': bindings}
    try:
        value = (prepare(cfg, out, bindings, args.arm) if args.stage == 'prepare' else
                 fit(cfg, out, bindings, args.arm, args.objective) if args.stage == 'fit' else
                 evaluate(cfg, out, bindings, args.arm))
        report.update(value, complete=True)
    except Exception as error:
        report['terminal_error'] = type(error).__name__+': '+str(error)
    report.update(elapsed_seconds=time.monotonic()-started,
                  peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  artifacts=[file_evidence(p, purpose='utility probe artifact') for p in sorted(out.iterdir()) if p.is_file()])
    if report['elapsed_seconds'] > 25:
        report.update(complete=False, terminal_error='StageBudgetExceeded')
    req(len(json.dumps(pilot.plain(report)))+sum(p.stat().st_size for p in out.iterdir()) <= 8 << 20, 'stage output cap')
    write_exclusive_json(out/'result.json', pilot.plain(report))
    print(json.dumps({k: report.get(k) for k in ('stage', 'complete', 'terminal_error', 'HIST_primary_gate', 'utility_minus_hard_nats', 'utility_minus_original_nats')}))
    return 0 if report['complete'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
