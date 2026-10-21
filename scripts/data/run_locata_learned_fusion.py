"""Out-of-fold posterior-only shared fusion heads; exploratory, not roles."""
import argparse
import csv
import io
import itertools
import json
import os
from pathlib import Path
import resource
import sys
import time
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/data'))
import analyze_locata_fusion as fusion
import run_locata_activity_pilot as pilot
from autorole.data import locata_audio_source as source

SCHEMA = 'autorole.locata_learned_fusion.v1'
HEADS = ('linear', 'mean_mlp', 'moment_mlp')
KS = (1, 2, 4, 15)
FOLD_SHA = ('f196c90368cba466a866f146397664e5f989802eac03fe87e61a99d47e354329',
            'a58d1b656a382e2755dfd89fe88d6f42b124ffa038ba9ad9a65c365fb656bfb6',
            'c7e61b5577f54c7c98bb5d0c902a114ebdc78d2f67ffdd016f1905dc0fedc7b8',
            '260658420e129ff2e05c97899b531c12a74d338dc3f7a8f259c0a34a76bd5abd')


def pinned_npz(artifact, cap=8 * 1024 * 1024):
    raw = pilot._read_pinned(artifact['path'], artifact['sha256'], cap)
    if len(raw) != artifact['size_bytes']: raise ValueError('NPZ size mismatch')
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        if sum(x.file_size for x in z.infolist()) > cap: raise ValueError('NPZ expanded size cap')
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        if len(set(z.files)) != len(z.files): raise ValueError('duplicate NPZ members')
        return {k: z[k] for k in z.files}


def load_oof(paths, shas, data):
    if len(paths) != 4 or tuple(shas) != FOLD_SHA or len(set(paths)) != 4: raise ValueError('four pinned distinct folds required')
    out = np.empty((256, 15, 3), dtype=np.float32); covered = np.zeros(256, dtype=bool); bindings = []
    for i, (path, sha) in enumerate(zip(paths, shas)):
        r = json.loads(pilot._read_pinned(path, sha, 256 * 1024))
        held = np.array_split(np.arange(256), 4)[i]; train = np.setdiff1d(np.arange(256), held)
        if (r.get('schema') != 'autorole.locata_crossfit_fold.v1' or not r.get('complete') or r.get('fold') != i
                or r.get('stage') != 'crossfit' or r.get('seed') != 81731 or r.get('epochs') != 32
                or r.get('parameters') != 23299 or r.get('normalizer_fit') != 'training complement only'
                or r.get('recording2_opened') is not False or r.get('recording3_opened') is not False
                or r.get('source_pcm_opened') is not False or r.get('input', {}).get('report_sha256') != pilot.PREPARE_SHA
                or r.get('runner_sha256_before') != r.get('runner_sha256_after')
                or r.get('fusion_sha256_before') != r.get('fusion_sha256_after')
                or r.get('provenance_before') != r.get('provenance_after')
                or r.get('provenance_before', {}).get('task_config_sha256') != '9318234228c0b82c665c1147b772cf366e4c7caa9b1d390f4c5545ba959d1cdf'
                or r.get('loss_last', np.inf) >= r.get('loss_first', -np.inf)):
            raise ValueError('crossfit report identity mismatch')
        a = pinned_npz(r['npz_artifact'])
        names = {'mean', 'std', 'loss_trace', 'parameter_0', 'parameter_1', 'parameter_2', 'parameter_3',
                 'train_indices', 'held_indices', 'train_cuts', 'held_cuts', 'held_labels', 'held_posterior', 'held_predictions'}
        if set(a) != names or any(not np.array_equal(a[k], v) for k, v in [('train_indices', train), ('held_indices', held),
                ('train_cuts', data['cuts'][train]), ('held_cuts', data['cuts'][held]), ('held_labels', data['labels'][held])]):
            raise ValueError('crossfit coverage or cut mismatch')
        shapes = {'mean': (724,), 'std': (724,), 'loss_trace': (33,), 'parameter_0': (724, 32),
                  'parameter_1': (32,), 'parameter_2': (32, 3), 'parameter_3': (3,)}
        if (any(a[k].shape != shape or a[k].dtype != np.float64 or not np.isfinite(a[k]).all() for k, shape in shapes.items())
                or np.any(a['std'] <= 0) or a['loss_trace'][-1] >= a['loss_trace'][0]
                or a['held_posterior'].shape != (64, 15, 3) or a['held_posterior'].dtype != np.float32
                or not np.isfinite(a['held_posterior']).all() or np.any(a['held_posterior'] < 0) or np.any(a['held_posterior'] > 1)
                or not np.allclose(a['held_posterior'].sum(axis=-1, dtype=np.float64), 1, atol=1e-6, rtol=0)
                or a['held_predictions'].dtype != np.uint8 or not np.array_equal(a['held_predictions'], a['held_posterior'].argmax(axis=-1))
                or covered[held].any()): raise ValueError('crossfit arrays invalid')
        if not np.array_equal(fusion.posterior(data['features'][held], a, 'mlp'), a['held_posterior']):
            raise ValueError('crossfit held posterior mismatch')
        out[held] = a['held_posterior']; covered[held] = True
        bindings.append({'report': str(Path(path).absolute()), 'sha256': sha, 'npz': r['npz_artifact']})
    if not covered.all(): raise ValueError('incomplete out-of-fold coverage')
    return out, bindings


def head_features(active, head):
    if (active.ndim != 3 or active.shape[2] != 3 or active.dtype != np.float32 or not 1 <= active.shape[1] <= 15
            or not np.isfinite(active).all() or np.any(active < 0) or np.any(active > 1)
            or not np.allclose(active.sum(axis=2, dtype=np.float64), 1, atol=1e-6, rtol=0) or head not in HEADS):
        raise ValueError('invalid active posteriors')
    v = active.astype(np.float64); mean = v.mean(axis=1)
    k = np.full((len(v), 1), np.log(v.shape[1]) / np.log(15))
    return np.concatenate((mean, v.max(axis=1), v.var(axis=1), k), axis=1) if head == 'moment_mlp' else np.concatenate((mean, k), axis=1)


def training_examples(oof, labels, head):
    if (oof.shape != (256, 15, 3) or labels.shape != (256,) or labels.dtype.kind not in 'iu'
            or np.any(labels < 0) or np.any(labels > 2) or head not in HEADS):
        raise ValueError('invalid training examples')
    rng = np.random.default_rng(81732); subset = np.full((256, 4, 15), -1, dtype=np.int8); rows = []
    for cut in range(256):
        for j, k in enumerate(KS):
            nodes = np.sort(rng.choice(15, size=k, replace=False)); subset[cut, j, :k] = nodes
            rows.append(head_features(oof[cut:cut+1, nodes, :], head)[0])
    return np.asarray(rows), np.repeat(labels, 4), subset


def fit_head(x, labels, head):
    if head not in HEADS or x.shape != (1024, 10 if head == 'moment_mlp' else 4) or labels.shape != (1024,):
        raise ValueError('invalid head training shape')
    if labels.dtype.kind not in 'iu' or np.any(labels > 2) or np.any(labels < 0):
        raise ValueError('invalid head training labels')
    counts = np.bincount(labels, minlength=3)
    if np.any(counts == 0) or not np.isfinite(x).all(): raise ValueError('invalid head training labels or features')
    mean = x.mean(axis=0); std = np.maximum(x.std(axis=0), 1e-6); x = (x - mean) / std
    dim = x.shape[1]; rng = np.random.default_rng(81733)
    if head == 'linear': params = [rng.normal(0, .01, (dim, 3)), np.zeros(3)]
    else:
        width = 28 if head == 'mean_mlp' else 16
        params = [rng.normal(0, np.sqrt(2 / dim), (dim, width)), np.zeros(width),
                  rng.normal(0, np.sqrt(2 / width), (width, 3)), np.zeros(3)]
    first = [np.zeros_like(p) for p in params]; second = [np.zeros_like(p) for p in params]; trace = []
    weights = len(labels) / (3 * counts)
    for epoch in range(33):
        loss, grads, _ = pilot.loss_gradient(x, labels, weights, params); trace.append(loss)
        if epoch == 32: break
        t = epoch + 1
        for i, (parameter, grad) in enumerate(zip(params, grads)):
            first[i] = .9 * first[i] + .1 * grad; second[i] = .999 * second[i] + .001 * grad * grad
            parameter -= .003 * (first[i] / (1 - .9 ** t)) / (np.sqrt(second[i] / (1 - .999 ** t)) + 1e-8)
    if not np.isfinite(trace).all() or trace[-1] >= trace[0]: raise ValueError('head loss did not decrease')
    arrays = {'mean': mean, 'std': std, 'loss_trace': np.asarray(trace), **{f'parameter_{i}': p for i, p in enumerate(params)}}
    return arrays


def predict(active, head, params):
    return model_predict_features(head_features(active, head), head, params)


def model_predict_features(x, head, params):
    x = (x - params['mean']) / params['std']
    logits = x @ params['parameter_0'] + params['parameter_1']
    if head != 'linear': logits = np.maximum(logits, 0) @ params['parameter_2'] + params['parameter_3']
    if not np.isfinite(logits).all(): raise ValueError('nonfinite head logits')
    return logits.argmax(axis=1).astype(np.uint8)


def load_head(path, sha, head, fold_bindings):
    r = json.loads(pilot._read_pinned(path, sha, 256 * 1024))
    if (r.get('schema') != SCHEMA or not r.get('complete') or r.get('stage') != 'fit' or r.get('head') != head
            or r.get('epochs') != 32 or r.get('seed') != 81733 or r.get('fold_bindings') != fold_bindings
            or r.get('source_pcm_opened') is not False or r.get('recording2_opened') is not False
            or r.get('recording3_opened') is not False or r.get('provenance_before') != r.get('provenance_after')
            or r.get('runner_sha256_before') != r.get('runner_sha256_after')
            or r.get('runner_sha256_before') != pilot.sha(Path(__file__).read_bytes())):
        raise ValueError('head report identity mismatch')
    a = pinned_npz(r['npz_artifact'])
    shapes = {'linear': [(4, 3), (3,)], 'mean_mlp': [(4, 28), (28,), (28, 3), (3,)],
              'moment_mlp': [(10, 16), (16,), (16, 3), (3,)]}[head]
    names = {'mean', 'std', 'loss_trace', 'sampled_subsets', 'train_predictions'} | {f'parameter_{i}' for i in range(len(shapes))}
    if (set(a) != names or a['mean'].shape != (shapes[0][0],) or a['std'].shape != a['mean'].shape
            or a['loss_trace'].shape != (33,) or np.any(a['std'] <= 0) or a['loss_trace'][-1] >= a['loss_trace'][0]
            or a['sampled_subsets'].shape != (256, 4, 15) or a['sampled_subsets'].dtype != np.int8
            or a['train_predictions'].shape != (1024,) or a['train_predictions'].dtype != np.uint8
            or np.any(a['train_predictions'] > 2)
            or any(a[f'parameter_{i}'].shape != shape for i, shape in enumerate(shapes))
            or any(a[k].dtype != np.float64 or not np.isfinite(a[k]).all() for k in names - {'sampled_subsets', 'train_predictions'})):
        raise ValueError('invalid saved head arrays')
    return a, {'report': str(Path(path).absolute()), 'sha256': sha, 'npz': r['npz_artifact']}


def load_mean(path, r1):
    report = json.loads(pilot._read_pinned(path, fusion.FUSION_SHA, 256 * 1024))
    if (report.get('schema') != fusion.SCHEMA or not report.get('complete') or report.get('csv_rows') != 5940
            or report['inputs'][0]['report_sha256'] != pilot.PREPARE_SHA
            or report['inputs'][1]['report_sha256'] != fusion.R2_SHA
            or any(report['models'][m]['report_sha256'] != pilot.FROZEN_MODEL_SHA[m] for m in ('energy', 'mlp'))):
        raise ValueError('frozen mean provenance mismatch')
    artifacts = [v for v in report['artifacts'] if v['path'].endswith('.npz')]
    if len(artifacts) != 1: raise ValueError('frozen mean artifact mismatch')
    saved = pinned_npz(artifacts[0])
    if (not np.array_equal(saved['r1_labels'], r1['labels']) or not np.array_equal(saved['r1_cuts'], r1['cuts'])
            or saved['mlp_posterior'].shape != (2, 256, 15, 3) or saved['mlp_posterior'].dtype != np.float32
            or saved['r2_labels'].shape != (256,) or saved['r2_labels'].dtype != np.uint8
            or saved['r2_cuts'].shape != (256,) or np.any(saved['r2_labels'] > 2)
            or not np.isfinite(saved['mlp_posterior']).all() or np.any(saved['mlp_posterior'] < 0)
            or np.any(saved['mlp_posterior'] > 1)
            or not np.allclose(saved['mlp_posterior'].sum(axis=-1, dtype=np.float64), 1, atol=1e-6, rtol=0)):
        raise ValueError('frozen mean arrays invalid')
    return report, saved


def evaluate(oof, r1, mean_report, saved, heads):
    probabilities = [oof, saved['mlp_posterior'][1]]; labels = [r1['labels'], saved['r2_labels']]
    records, summaries, saved_predictions = [], {}, {}
    for name in (*HEADS, 'mean'):
        summaries[name] = {}
        for k in KS:
            groups = []
            for s in range(2):
                entries = []
                for subset in itertools.combinations(range(15), k):
                    active = probabilities[s][:, subset, :]
                    pred = (np.argmax(active.mean(axis=1, dtype=np.float64), axis=1).astype(np.uint8)
                            if name == 'mean' else predict(active, name, heads[name]))
                    metric = pilot.metrics(labels[s], pred); entries.append((subset, metric, pred))
                    records.append((name, s + 1, k, '|'.join(map(str, subset)), metric['accuracy'], metric['macro_f1'],
                                    *metric['per_class_f1'], json.dumps(metric['confusion'])))
                groups.append(entries)
            own = [fusion.best(v) for v in groups]
            frozen_subset = tuple(range(15)) if k == 15 else tuple(mean_report['summaries']['mlp'][str(k)]['r1_selected_subset'])
            details = {'own_r1_subset': list(own[0][0]), 'r2_in_sample_subset': list(own[1][0]),
                       'frozen_mean_r1_subset': list(frozen_subset), 'cost': fusion.cost(k, 'mlp'),
                       'receiver_classifier_macs': {'linear': 12, 'mean_mlp': 196, 'moment_mlp': 208, 'mean': 0}[name]}
            for s, entries in enumerate(groups):
                by_key = {v[0]: v for v in entries}; controls = {}
                for label, subset in [('own_r1', own[0][0]), ('r2_in_sample', own[1][0]), ('frozen_mean_r1', frozen_subset)]:
                    entry = by_key[subset]; controls[label] = {'subset': list(subset), **entry[1]}
                    saved_predictions[f'{name}_r{s+1}_k{k}_{label}'] = entry[2]
                details[f'r{s+1}'] = controls
            summaries[name][str(k)] = details
    return summaries, records, saved_predictions, positive_flag(summaries)


def positive_flag(summaries):
    positive = False
    for k in (2, 4):
        m = summaries['moment_mlp'][str(k)]['r2']['frozen_mean_r1']
        controls = [summaries[n][str(k)]['r2']['frozen_mean_r1'] for n in ('linear', 'mean_mlp', 'mean')]
        positive |= all(m['macro_f1'] - c['macro_f1'] > .01 and m['accuracy'] >= c['accuracy']
                        and m['per_class_f1'][1] >= c['per_class_f1'][1] for c in controls)
    return bool(positive)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--actual', action='store_true')
    parser.add_argument('--stage', choices=('fit', 'evaluate'))
    parser.add_argument('--head', choices=HEADS)
    parser.add_argument('--fold-report', action='append', default=[])
    parser.add_argument('--fold-sha256', action='append', default=[])
    for name in ('r1-report', 'fusion-report', 'linear-report', 'linear-sha256', 'mean-mlp-report', 'mean-mlp-sha256',
                 'moment-mlp-report', 'moment-mlp-sha256', 'output-json', 'output-npz', 'output-csv'):
        parser.add_argument('--' + name)
    command_args = list(sys.argv[1:] if argv is None else argv); args = parser.parse_args(command_args)
    if not args.actual:
        print(json.dumps({'mode': 'dry_run', 'source_read': False})); return 0
    if (not args.stage or not args.r1_report or not args.output_json or not args.output_npz
            or len(args.fold_report) != 4 or len(args.fold_sha256) != 4
            or (args.stage == 'fit' and (not args.head or args.fusion_report or args.output_csv))
            or (args.stage == 'evaluate' and (args.head or not args.fusion_report or not args.output_csv
                or not all((args.linear_report, args.linear_sha256, args.mean_mlp_report, args.mean_mlp_sha256,
                            args.moment_mlp_report, args.moment_mlp_sha256))))):
        parser.error('stage requires its frozen reports and output paths')
    values = [args.output_json, args.output_npz] + ([args.output_csv] if args.stage == 'evaluate' else [])
    paths = [Path(pilot.qualifier._output_path(value)) for value in values]
    if len(set(paths)) != len(paths): raise ValueError('duplicate output paths')
    fd = fusion.exclusive(paths[0]); started = time.monotonic()
    result = {'schema': SCHEMA, 'complete': False, 'stage': args.stage, 'head': args.head,
              'argv': [str(Path(__file__).absolute()), *command_args], 'source_pcm_opened': False,
              'recording2_opened': args.stage == 'evaluate', 'recording3_opened': False,
              'scope': 'within-recording OOF development; consumed R2 selection, no independent confirmation or role evidence'}
    try:
        result['resource_gate'] = source._resources(paths[0].parent, 8 * 1024 * 1024)
        before = pilot.provenance(); runner_before = pilot.sha(Path(__file__).read_bytes())
        fusion_before = pilot.sha(Path(fusion.__file__).read_bytes())
        result.update(provenance_before=before, runner_sha256_before=runner_before, fusion_sha256_before=fusion_before)
        r1, binding = fusion.load_features(args.r1_report, pilot.PREPARE_SHA, 1); result['input'] = binding
        oof, folds = load_oof(args.fold_report, args.fold_sha256, r1); result['fold_bindings'] = folds
        if args.stage == 'fit':
            x, labels, subsets = training_examples(oof, r1['labels'], args.head)
            arrays = fit_head(x, labels, args.head)
            predictions = model_predict_features(x, args.head, arrays)
            arrays.update(sampled_subsets=subsets, train_predictions=predictions)
            result.update(epochs=32, seed=81733, subset_seed=81732, example_order='cut-major K=1,2,4,15',
                          examples=1024, class_counts=np.bincount(labels, minlength=3).tolist(),
                          parameters=sum(arrays[f'parameter_{i}'].size for i in range(2 if args.head == 'linear' else 4)),
                          classifier_macs={'linear': 12, 'mean_mlp': 196, 'moment_mlp': 208}[args.head],
                          loss_first=float(arrays['loss_trace'][0]), loss_last=float(arrays['loss_trace'][-1]),
                          train_metrics=pilot.metrics(labels, predictions), model_training=True)
        else:
            report, saved = load_mean(args.fusion_report, r1)
            heads, head_bindings = {}, {}
            for name in HEADS:
                field = name.replace('-', '_')
                heads[name], head_bindings[name] = load_head(getattr(args, field + '_report'), getattr(args, field + '_sha256'), name, folds)
            summaries, rows, arrays, positive = evaluate(oof, r1, report, saved, heads)
            arrays.update(r1_labels=r1['labels'], r2_labels=saved['r2_labels'], r1_cuts=r1['cuts'], r2_cuts=saved['r2_cuts'])
            with os.fdopen(fusion.exclusive(paths[2]), 'w', newline='') as stream:
                writer = csv.writer(stream); writer.writerow(['model', 'recording', 'k', 'subset', 'accuracy', 'macro_f1',
                                                             'f1_class_0', 'f1_class_1', 'f1_class_2', 'confusion']); writer.writerows(rows)
            result.update(summaries=summaries, csv_rows=len(rows), exploratory_moment_information_flag=positive,
                          fusion_report_sha256=fusion.FUSION_SHA, head_bindings=head_bindings, model_training=False,
                          exclusions='All K base histories, calls and posterior messages paid; receiver moment work extra, not energy or role evidence.')
        with os.fdopen(fusion.exclusive(paths[1]), 'wb') as stream: np.savez_compressed(stream, **arrays)
        artifact = {'path': str(paths[1]), 'sha256': pilot.sha(paths[1].read_bytes()), 'size_bytes': paths[1].stat().st_size}
        after = pilot.provenance(); runner_after = pilot.sha(Path(__file__).read_bytes()); fusion_after = pilot.sha(Path(fusion.__file__).read_bytes())
        result.update(provenance_after=after, runner_sha256_after=runner_after, fusion_sha256_after=fusion_after)
        if before != after or runner_before != runner_after or fusion_before != fusion_after: raise ValueError('provenance changed')
        result.update(complete=True, npz_artifact=artifact)
        if args.stage == 'evaluate':
            result['csv_artifact'] = {'path': str(paths[2]), 'sha256': pilot.sha(paths[2].read_bytes()), 'size_bytes': paths[2].stat().st_size}
    except Exception as exc:
        result['terminal_error'] = f'{type(exc).__name__}: {exc}'
    result['elapsed_seconds'] = time.monotonic() - started; result['peak_rss_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    encoded = (json.dumps(result, sort_keys=True, allow_nan=False) + '\n').encode()
    if result['complete'] and len(encoded) + sum(p.stat().st_size for p in paths[1:]) > 8 * 1024 * 1024:
        result.update(complete=False, terminal_error='output size cap exceeded')
        encoded = (json.dumps(result, sort_keys=True, allow_nan=False) + '\n').encode()
    with os.fdopen(fd, 'wb') as stream: stream.write(encoded)
    return 0 if result['complete'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
