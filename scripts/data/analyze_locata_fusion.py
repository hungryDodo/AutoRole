"""Frozen, saved-feature LOCATA subset opportunity analysis; no source audio."""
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
import run_locata_activity_pilot as pilot
from autorole.data import locata_audio_source as source

R2_SHA = '8fe812ea3fd11548ef75df19efd17f8f47e48a1696488f970126485b83a2c763'
SCHEMA = 'autorole.locata_fusion_opportunity.v1'


def load_features(path, expected, recording):
    report = json.loads(pilot._read_pinned(path, expected, 256 * 1024))
    stage = 'prepare' if recording == 1 else 'selection'
    if (report.get('schema') != pilot.SCHEMA or report.get('stage') != stage
            or report.get('complete') is not True
            or report.get('source_recording') != (pilot.RECORDING if recording == 1 else pilot.R2_RECORDING)
            or (recording == 2 and report.get('recording3_opened') is not False)):
        raise ValueError('input report identity mismatch')
    artifact = report['npz_artifact']
    raw = pilot._read_pinned(artifact['path'], artifact['sha256'], 16 * 1024 * 1024)
    if len(raw) != artifact['size_bytes']:
        raise ValueError('input array size mismatch')
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        if sum(x.file_size for x in z.infolist()) > 16 * 1024 * 1024:
            raise ValueError('expanded input exceeds cap')
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        names = {'features', 'labels', 'endpoint_indices', 'cuts'}
        if recording == 2:
            names |= {'energy_predictions', 'mlp_predictions'}
        if len(z.files) != len(names) or set(z.files) != names:
            raise ValueError('unexpected input arrays')
        arrays = {name: z[name] for name in names}
    endpoints = np.arange(12000, 2867119 if recording == 1 else 3006464, 960, dtype=np.int64)
    ids = np.linspace(0, len(endpoints) - 1, 256, dtype=np.int64)
    if (arrays['features'].shape != (256, 15, 724) or arrays['features'].dtype != np.float32
            or not np.isfinite(arrays['features']).all() or arrays['labels'].shape != (256,)
            or arrays['labels'].dtype != np.uint8 or np.any(arrays['labels'] > 2)
            or arrays['cuts'].dtype.kind not in 'iu' or arrays['endpoint_indices'].dtype.kind not in 'iu'
            or not np.array_equal(arrays['endpoint_indices'], ids)
            or not np.array_equal(arrays['cuts'], endpoints[ids])):
        raise ValueError('invalid feature cohort')
    for key in ('energy_predictions', 'mlp_predictions'):
        if key in arrays and (arrays[key].shape != (256, 15) or arrays[key].dtype != np.uint8 or np.any(arrays[key] > 2)):
            raise ValueError('invalid stored predictions')
    return arrays, {'report': str(Path(path).absolute()), 'report_sha256': expected, **artifact}


def posterior(features, model, method):
    x = (features.astype(np.float64) - model['mean']) / model['std']
    logits = (x[..., :4] if method == 'energy' else x) @ model['parameter_0'] + model['parameter_1']
    if method == 'mlp':
        logits = np.maximum(logits, 0) @ model['parameter_2'] + model['parameter_3']
    if not np.isfinite(logits).all():
        raise ValueError('nonfinite logits')
    e = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return (e / e.sum(axis=-1, keepdims=True)).astype(np.float32)


def enumerate_subsets(probabilities, labels, ks):
    if (probabilities.ndim != 3 or probabilities.shape[2] != 3 or probabilities.dtype != np.float32
            or labels.shape != (len(probabilities),) or labels.dtype.kind not in 'iu' or not np.isfinite(probabilities).all()
            or np.any(probabilities < 0) or not np.allclose(probabilities.sum(axis=2, dtype=np.float64), 1, rtol=0, atol=1e-6)
            or np.any(labels > 2) or np.any(labels < 0)
            or any(isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)) or k <= 0 for k in ks)):
        raise ValueError('invalid posterior input')
    rows = {}
    for k in ks:
        entries = []
        for subset in itertools.combinations(range(probabilities.shape[1]), k):
            prediction = np.argmax(probabilities[:, subset, :].mean(axis=1, dtype=np.float64), axis=1)
            entries.append((subset, pilot.metrics(labels, prediction), prediction))
        if not entries:
            raise ValueError('invalid subset size')
        rows[k] = entries
    return rows


def best(entries, accuracy_first=False):
    return min(entries, key=lambda e: ((-e[1]['accuracy'], -e[1]['macro_f1']) if accuracy_first
                                       else (-e[1]['macro_f1'], -e[1]['accuracy'])) + (e[0],))


def cost(k, method):
    return {'history_samples': 9600 * k, 'frontend_calls': k, 'classifier_calls': k,
            'float32_posterior_payload_bytes': 12 * k, 'classifier_macs': k * (12 if method == 'energy' else 23264)}


def analyze(probabilities, labels, ks=(1, 2, 4)):
    entries = [enumerate_subsets(probabilities[i], labels[i], ks) for i in range(2)]
    result, csvrows, oracle = {}, [], []
    for k in ks:
        selections = [best(entries[s][k]) for s in range(2)]
        group = {'r1_selected_subset': list(selections[0][0]), 'r2_in_sample_subset': list(selections[1][0]),
                 'oracle_scope': 'illegal label-dependent availability using all channels; not a macro-F1 optimum'}
        masks = []
        for s in range(2):
            rows = entries[s][k]
            by_subset = {row[0]: row for row in rows}
            availability = np.logical_or.reduce([row[2] == labels[s] for row in rows])
            masks.append(availability)
            acc = np.array([r[1]['accuracy'] for r in rows]); f1 = np.array([r[1]['macro_f1'] for r in rows])
            named = {'r1_selected': by_subset[selections[0][0]], 'r2_in_sample': by_subset[selections[1][0]],
                     'best_static_accuracy': best(rows, True)}
            group[f'r{s + 1}'] = {'distribution': {'accuracy': [float(acc.min()), float(acc.mean()), float(acc.max())],
                                                     'macro_f1': [float(f1.min()), float(f1.mean()), float(f1.max())]},
                                  'controls': {name: {'subset': list(row[0]), **row[1],
                                             'blocks': [pilot.metrics(labels[s][b], row[2][b]) for b in np.array_split(np.arange(len(labels[s])), 10) if len(b)]}
                                               for name, row in named.items()},
                                  'oracle_correct': int(availability.sum()),
                                  'oracle_class_correct': [int(np.sum(availability & (labels[s] == c))) for c in range(3)],
                                  'oracle_class_support': [int(np.sum(labels[s] == c)) for c in range(3)]}
            a, b = named['r1_selected'][2], named['r2_in_sample'][2]
            group[f'r{s + 1}']['selected_pair'] = {'disagreement': float(np.mean(a != b)),
                'joint_error': float(np.mean((a != labels[s]) & (b != labels[s])))}
            group[f'r{s + 1}']['oracle_minus_best_static_accuracy'] = (
                float(availability.mean()) - named['best_static_accuracy'][1]['accuracy'])
            if k == 1:
                group[f'r{s + 1}']['per_node'] = [{'node': row[0][0], **row[1]} for row in rows]
            for subset, metric, _ in rows:
                csvrows.append((s + 1, k, '|'.join(map(str, subset)), metric['accuracy'], metric['macro_f1'],
                                *metric['per_class_f1'], json.dumps(metric['confusion'])))
        result[str(k)] = group
        oracle.append(masks)
    return result, csvrows, np.asarray(oracle, dtype=bool)


def exclusive(path):
    return os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_NOFOLLOW', 0), 0o600)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--actual', action='store_true')
    for name in ('r1-report', 'r2-report', 'energy-report', 'mlp-report', 'output-json', 'output-csv', 'output-npz'):
        p.add_argument('--' + name)
    command_args = list(sys.argv[1:] if argv is None else argv)
    args = p.parse_args(command_args)
    if not args.actual:
        print(json.dumps({'mode': 'dry_run', 'source_read': False})); return 0
    if not all(vars(args)[key] for key in ('r1_report', 'r2_report', 'energy_report', 'mlp_report', 'output_json', 'output_csv', 'output_npz')):
        p.error('actual mode requires all report and output paths')
    paths = [Path(pilot.qualifier._output_path(value)) for value in (args.output_json, args.output_csv, args.output_npz)]
    if len(set(paths)) != 3 or any(x.exists() or x.is_symlink() or not x.parent.is_dir() for x in paths):
        raise ValueError('output exists or parent missing')
    outfd = exclusive(paths[0]); started = time.monotonic()
    result = {'schema': SCHEMA, 'complete': False, 'recording3_opened': False, 'model_training': False,
              'source_pcm_opened': False, 'argv': [str(Path(__file__).absolute()), *command_args],
              'scope': 'exploratory saved-feature analysis; no role, radio, energy or fresh confirmation'}
    try:
        result['resource_gate'] = source._resources(paths[0].parent, 8 * 1024 * 1024)
        instrument_before = pilot.sha(Path(__file__).read_bytes())
        before = pilot.provenance()
        r1, b1 = load_features(args.r1_report, pilot.PREPARE_SHA, 1)
        r2, b2 = load_features(args.r2_report, R2_SHA, 2)
        models, bindings = {}, {}
        for method in ('energy', 'mlp'):
            models[method], bindings[method] = pilot.load_frozen_model(getattr(args, method + '_report'), pilot.FROZEN_MODEL_SHA[method], method)
        if not np.array_equal(models['energy']['mean'], models['mlp']['mean']) or not np.array_equal(models['energy']['std'], models['mlp']['std']):
            raise ValueError('frozen normalizers differ')
        labels = [r1['labels'], r2['labels']]; allrows = []; arrays = {}
        summaries = {}
        for method in ('energy', 'mlp'):
            probs = [posterior(x['features'], models[method], method) for x in (r1, r2)]
            summaries[method], rows, masks = analyze(probs, labels)
            arrays[method + '_posterior'] = np.asarray(probs); arrays[method + '_oracle'] = masks
            allrows.extend((method,) + row for row in rows)
            for k in (1, 2, 4): summaries[method][str(k)]['fixed_cost'] = cost(k, method)
            for s in range(2):
                local = np.argmax(probs[s], axis=2)
                pairs = [{'nodes': [i, j], 'disagreement': float(np.mean(local[:, i] != local[:, j])),
                          'joint_error': float(np.mean((local[:, i] != labels[s]) & (local[:, j] != labels[s])))}
                         for i, j in itertools.combinations(range(15), 2)]
                full = np.argmax(probs[s].mean(axis=1, dtype=np.float64), axis=1)
                summaries[method][f'r{s+1}_all15'] = {'metrics': pilot.metrics(labels[s], full), 'cost': cost(15, method),
                    'blocks': [pilot.metrics(labels[s][b], full[b]) for b in np.array_split(np.arange(256), 10)], 'pairs': pairs}
        arrays.update(r1_labels=labels[0], r2_labels=labels[1], r1_cuts=r1['cuts'], r2_cuts=r2['cuts'])
        with os.fdopen(exclusive(paths[1]), 'w', newline='') as f:
            writer = csv.writer(f); writer.writerow(['model', 'recording', 'k', 'subset', 'accuracy', 'macro_f1', 'f1_class_0', 'f1_class_1', 'f1_class_2', 'confusion']); writer.writerows(allrows)
        with os.fdopen(exclusive(paths[2]), 'wb') as f: np.savez_compressed(f, **arrays)
        if sum(x.stat().st_size for x in paths[1:]) > 8 * 1024 * 1024: raise ValueError('output size cap exceeded')
        after = pilot.provenance()
        instrument_after = pilot.sha(Path(__file__).read_bytes())
        if before != after or instrument_before != instrument_after: raise ValueError('provenance changed during analysis')
        result.update(complete=True, inputs=[b1, b2], models=bindings, summaries=summaries, csv_rows=len(allrows),
                      instrument_sha256_before=instrument_before, instrument_sha256_after=instrument_after,
                      oracle_cost_scope='All 15 channel outputs and labels are required; no fixed-K acquisition cost is assigned.',
                      small_opportunity_flag={m: all(summaries[m][str(k)]['r2']['oracle_minus_best_static_accuracy'] < .02
                                                        for k in (1, 2, 4)) for m in summaries},
                      provenance_before=before, provenance_after=after,
                      artifacts=[{'path': str(x), 'size_bytes': x.stat().st_size, 'sha256': pilot.sha(x.read_bytes())} for x in paths[1:]],
                      exclusions='No frontend, radio, headers, energy or physical measurements; no legal oracle cost.')
    except Exception as exc:
        result['terminal_error'] = f'{type(exc).__name__}: {exc}'
    result['elapsed_seconds'] = time.monotonic() - started
    result['peak_rss_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    encoded = (json.dumps(result, sort_keys=True, allow_nan=False) + '\n').encode()
    if result['complete'] and len(encoded) + sum(x.stat().st_size for x in paths[1:]) > 8 * 1024 * 1024:
        result = {'schema': SCHEMA, 'complete': False, 'terminal_error': 'output size cap exceeded'}
        encoded = (json.dumps(result, sort_keys=True) + '\n').encode()
    with os.fdopen(outfd, 'wb') as f: f.write(encoded)
    return 0 if result['complete'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
