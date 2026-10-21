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
FUSION_SHA = '277a76b5fb177cd500a21893cd0cac06539f9a40ba48b7e438fac4bff58740a0'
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


def combine(active, decoder='mean'):
    if active.ndim != 3 or active.shape[-1] != 3 or active.shape[1] == 0 or decoder not in ('mean', 'confidence_gate', 'certainty_weighted'):
        raise ValueError('invalid decoder input')
    if decoder == 'mean':
        return active.mean(axis=1, dtype=np.float64)
    if decoder == 'confidence_gate':
        index = np.argmax(active.max(axis=2), axis=1)
        return active[np.arange(len(active)), index].astype(np.float64)
    values = active.astype(np.float64)
    totals = values.sum(axis=2, keepdims=True)
    normalized = np.divide(values, totals, out=np.full_like(values, 1 / 3), where=totals > 0)
    logs = np.zeros_like(normalized)
    np.log(normalized, out=logs, where=normalized > 0)
    weights = np.clip(1 + np.sum(normalized * logs, axis=2) / np.log(3), 0, 1)
    weight_sum = weights.sum(axis=1, keepdims=True)
    weights = np.divide(weights, weight_sum, out=np.full_like(weights, 1 / active.shape[1]), where=weight_sum > 1e-12)
    return np.sum(values * weights[:, :, None], axis=1)


def enumerate_subsets(probabilities, labels, ks, decoder='mean'):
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
            prediction = np.argmax(combine(probabilities[:, subset, :], decoder), axis=1)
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


def analyze(probabilities, labels, ks=(1, 2, 4), decoder='mean'):
    entries = [enumerate_subsets(probabilities[i], labels[i], ks, decoder) for i in range(2)]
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


def transition_age(target, cuts):
    if (target.ndim != 1 or target.dtype.kind not in 'iu' or cuts.ndim != 1 or cuts.dtype.kind not in 'iu'
            or np.any(target > 2) or np.any(target < 0) or np.any(cuts < 0) or np.any(cuts >= len(target))):
        raise ValueError('invalid transition inputs')
    transitions = np.flatnonzero(target[1:] != target[:-1]).astype(np.int64) + 1
    index = np.searchsorted(transitions, cuts, side='right') - 1
    ages = np.full(len(cuts), -1, dtype=np.int64)
    mask = index >= 0
    ages[mask] = cuts[mask] - transitions[index[mask]]
    bins = np.where(ages < 0, 0, np.where(ages < 1920, 1, np.where(ages < 9600, 2, 3))).astype(np.uint8)
    return transitions, ages, bins


def slice_metrics(labels, predictions, oracle=None):
    if len(labels) == 0:
        return {'support': 0, 'class_counts': [0, 0, 0], 'metrics': None, 'class_error': [None] * 3,
                'oracle_correct': None, 'oracle_recoverable_errors': None, 'oracle_unavailable_errors': None,
                'oracle_class_correct': [None] * 3}
    counts = np.bincount(labels, minlength=3)
    error = predictions != labels
    return {'support': len(labels), 'class_counts': counts.tolist(), 'metrics': pilot.metrics(labels, predictions),
            'class_error': [float(error[labels == c].mean()) if counts[c] else None for c in range(3)],
            'oracle_correct': int(oracle.sum()) if oracle is not None else None,
            'oracle_recoverable_errors': int(oracle.sum() - np.sum(~error)) if oracle is not None else None,
            'oracle_unavailable_errors': int(len(labels) - oracle.sum()) if oracle is not None else None,
            'oracle_class_correct': [int(np.sum(oracle & (labels == c))) if oracle is not None else None for c in range(3)]}


def standardized_error(detail, overall_counts):
    total = sum(overall_counts)
    if not total or any(overall_counts[c] and detail['class_error'][c] is None for c in range(3)):
        return None
    return sum(overall_counts[c] * (detail['class_error'][c] or 0) for c in range(3)) / total


def priority(near, stable, error_count, overall_counts):
    if not error_count or near['support'] < 24 or stable['support'] < 24 or min(near['class_counts'] + stable['class_counts']) < 5:
        return 'insufficient'
    a, b = standardized_error(near, overall_counts), standardized_error(stable, overall_counts)
    if a is None or b is None:
        return 'insufficient'
    near_errors = near['support'] - int(np.trace(near['metrics']['confusion']))
    return 'boundary_dominant' if 3 * near_errors >= 2 * error_count and a >= 2 * b else 'mixed'


def diagnostic_slices(labels, predictions, bins, oracle=None, observations_per_cut=1):
    masks = {'all': np.ones(len(labels), dtype=bool), 'initial_unknown': bins == 0,
             'near40': bins == 1, 'mid200': bins == 2, 'near_under200': (bins == 1) | (bins == 2), 'stable200plus': bins == 3}
    overall = np.bincount(labels, minlength=3).tolist()
    details = {}
    for name, mask in masks.items():
        detail = slice_metrics(labels[mask], predictions[mask], None if oracle is None else oracle[mask])
        if detail['support'] % observations_per_cut or any(n % observations_per_cut for n in detail['class_counts']):
            raise ValueError('slice support is not a whole number of time cuts')
        detail.update(unique_timecuts=detail['support'] // observations_per_cut,
                      class_counts_timecuts=[n // observations_per_cut for n in detail['class_counts']],
                      observations_per_cut=observations_per_cut,
                      support_unit='channel_observations' if observations_per_cut > 1 else 'time_cuts')
        detail['standardized_error'] = standardized_error(detail, overall)
        details[name] = detail
    return details


def feature_shift(features, labels, mean, std):
    z = (features.astype(np.float64) - mean) / std
    out = {}
    for name, sl in [('energy4', slice(0, 4)), ('logmel720', slice(4, 724))]:
        block = z[:, :, sl]; groups = {}
        for label in ('all', 0, 1, 2):
            v = block if label == 'all' else block[labels == label]
            groups[str(label)] = {'support_cuts': len(v), 'feature_values': int(v.size), 'mean_z': float(v.mean()) if v.size else None,
                'rms_z': float(np.sqrt(np.mean(v * v))) if v.size else None,
                'abs_gt5': int(np.sum(np.abs(v) > 5)), 'abs_gt10': int(np.sum(np.abs(v) > 10)),
                'per_channel': [{'feature_values': int(v[:, c].size), 'mean_z': float(v[:, c].mean()), 'rms_z': float(np.sqrt(np.mean(v[:, c] ** 2))),
                    'abs_gt5': int(np.sum(np.abs(v[:, c]) > 5)), 'abs_gt10': int(np.sum(np.abs(v[:, c]) > 10))}
                    for c in range(15)] if v.size else None}
        out[name] = groups
    return out


def confidence_summary(labels, prediction, confidence):
    result = {}
    for c in range(3):
        result[str(c)] = {}
        for name, m in [('correct', prediction == labels), ('wrong', prediction != labels)]:
            values = confidence[(labels == c) & m]
            result[str(c)][name] = {'support': len(values), 'mean': float(values.mean()) if len(values) else None,
                                    'median': float(np.median(values)) if len(values) else None}
    return result


def run_diagnostics(args, paths, result):
    result['resource_gate'] = source._resources(paths[0].parent, 8 * 1024 * 1024)
    before = pilot.provenance(); script_before = pilot.sha(Path(__file__).read_bytes())
    fusion = json.loads(pilot._read_pinned(args.fusion_report, FUSION_SHA, 256 * 1024))
    if fusion.get('complete') is not True or fusion.get('schema') != SCHEMA or fusion.get('csv_rows') != 5940:
        raise ValueError('invalid frozen fusion report')
    artifacts = [a for a in fusion['artifacts'] if a['path'].endswith('.npz')]
    if len(artifacts) != 1: raise ValueError('invalid fusion NPZ binding')
    artifact = artifacts[0]
    raw = pilot._read_pinned(artifact['path'], artifact['sha256'], 8 * 1024 * 1024)
    if len(raw) != artifact['size_bytes']: raise ValueError('fusion NPZ size mismatch')
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        if sum(i.file_size for i in z.infolist()) > 8 * 1024 * 1024: raise ValueError('fusion NPZ expanded cap')
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        names = {'energy_posterior', 'mlp_posterior', 'energy_oracle', 'mlp_oracle', 'r1_labels', 'r2_labels', 'r1_cuts', 'r2_cuts'}
        if len(z.files) != len(names) or set(z.files) != names: raise ValueError('fusion NPZ member mismatch')
        saved = {name: z[name] for name in names}
    data, bindings = [], []
    for path, sha, recording in [(args.r1_report, pilot.PREPARE_SHA, 1), (args.r2_report, R2_SHA, 2)]:
        values, binding = load_features(path, sha, recording); data.append(values); bindings.append(binding)
    models, model_bindings = {}, {}
    for method in ('energy', 'mlp'):
        models[method], model_bindings[method] = pilot.load_frozen_model(getattr(args, method + '_report'), pilot.FROZEN_MODEL_SHA[method], method)
    if not np.array_equal(models['energy']['mean'], models['mlp']['mean']) or not np.array_equal(models['energy']['std'], models['mlp']['std']):
        raise ValueError('frozen normalizers differ')
    result['selection_labels_accessed'] = True
    label_sources = [pilot.qualifier.load_labels(), pilot.qualifier.load_recording2_labels(args.r2_metadata_dir)]
    ages, bins, transitions = [], [], []
    for s in range(2):
        y, cuts = data[s]['labels'], data[s]['cuts']
        if not np.array_equal(saved[f'r{s+1}_labels'], y) or not np.array_equal(saved[f'r{s+1}_cuts'], cuts):
            raise ValueError('fusion labels or cuts mismatch')
        target = label_sources[s][0] + label_sources[s][1]
        if not np.array_equal(target[cuts], y): raise ValueError('VAD target mismatch')
        t, a, b = transition_age(target, cuts); transitions.append(t); ages.append(a); bins.append(b)
    rows, analyses = [], {}
    for method in ('energy', 'mlp'):
        p = saved[method + '_posterior']; oracle = saved[method + '_oracle']
        if (p.shape != (2, 256, 15, 3) or p.dtype != np.float32 or not np.isfinite(p).all()
                or np.any(p < 0) or not np.allclose(p.sum(axis=-1, dtype=np.float64), 1, rtol=0, atol=1e-6)
                or oracle.shape != (3, 2, 256) or oracle.dtype != bool):
            raise ValueError('fusion posterior/oracle shape mismatch')
        analyses[method] = {}
        for s in range(2):
            y = data[s]['labels']; probs = p[s]; controls = {}
            local = np.argmax(probs, axis=2)
            for c, prior in enumerate(fusion['summaries'][method]['1'][f'r{s+1}']['per_node']):
                if pilot.metrics(y, local[:, c])['confusion'] != prior['confusion']:
                    raise ValueError('frozen per-node score mismatch')
            mono_y = np.repeat(y, 15); mono_p = local.reshape(-1); mono_bins = np.repeat(bins[s], 15)
            controls['pooled_mono'] = (mono_y, mono_p, mono_bins, None, np.max(probs, axis=2).reshape(-1))
            for ki, k in enumerate((1, 2, 4)):
                group = fusion['summaries'][method][str(k)]
                for name, key in [('r1_chosen', 'r1_selected_subset'), ('r2_in_sample', 'r2_in_sample_subset')]:
                    subset = group[key]
                    if len(subset) != k or sorted(set(subset)) != subset or any(i < 0 or i >= 15 for i in subset): raise ValueError('invalid frozen subset')
                    q = probs[:, subset, :].mean(axis=1, dtype=np.float64)
                    pred = np.argmax(q, axis=1)
                    if np.any((pred == y) & ~oracle[ki, s]): raise ValueError('oracle omits a correct subset')
                    expected = group[f'r{s+1}']['controls']['r1_selected' if name == 'r1_chosen' else 'r2_in_sample']
                    if pilot.metrics(y, pred)['confusion'] != expected['confusion']: raise ValueError('frozen static score mismatch')
                    controls[f'{name}_K{k}'] = (y, pred, bins[s], oracle[ki, s], q.max(axis=1))
            q = probs.mean(axis=1, dtype=np.float64); pred = np.argmax(q, axis=1)
            if pilot.metrics(y, pred)['confusion'] != fusion['summaries'][method][f'r{s+1}_all15']['metrics']['confusion']:
                raise ValueError('frozen all15 score mismatch')
            controls['all15'] = (y, pred, bins[s], None, q.max(axis=1))
            details = {}
            for name, (yy, pp, bb, oo, conf) in controls.items():
                slices = diagnostic_slices(yy, pp, bb, oo, observations_per_cut=15 if name == 'pooled_mono' else 1)
                details[name] = {'slices': slices, 'confidence': confidence_summary(yy, pp, conf)}
                for binname, value in slices.items(): rows.append((method, s + 1, name, binname, json.dumps(value, sort_keys=True)))
            if method == 'mlp':
                primary = details['r1_chosen_K1']['slices']
                errors = len(y) - int(np.trace(primary['all']['metrics']['confusion']))
                details['priority_r1_chosen_K1'] = priority(primary['near_under200'], primary['stable200plus'], errors, primary['all']['class_counts'])
            analyses[method][f'r{s+1}'] = details
    mean, std = models['energy']['mean'], models['energy']['std']
    shifts = [feature_shift(d['features'], d['labels'], mean, std) for d in data]
    vector_differences = {}
    for name, sl in [('energy4', slice(0, 4)), ('logmel720', slice(4, 724))]:
        vector_differences[name] = {}
        for c in ('all', 0, 1, 2):
            vectors = []
            for d in data:
                subset = d['features'] if c == 'all' else d['features'][d['labels'] == c]
                vectors.append(((subset.astype(np.float64) - mean) / std)[:, :, sl].mean(axis=(0, 1)) if len(subset) else None)
            vector_differences[name][str(c)] = float(np.sqrt(np.mean((vectors[1] - vectors[0]) ** 2))) if all(v is not None for v in vectors) else None
    with os.fdopen(exclusive(paths[1]), 'w', newline='') as f:
        writer = csv.writer(f); writer.writerow(['model', 'recording', 'control', 'bin', 'metrics_json']); writer.writerows(rows)
    with os.fdopen(exclusive(paths[2]), 'wb') as f:
        np.savez_compressed(f, r1_transitions=transitions[0], r2_transitions=transitions[1],
                            r1_ages=ages[0], r2_ages=ages[1], r1_bins=bins[0], r2_bins=bins[1])
    after = pilot.provenance(); script_after = pilot.sha(Path(__file__).read_bytes())
    if before != after or script_before != script_after: raise ValueError('provenance changed during analysis')
    result.update(complete=True, fusion_sha256=FUSION_SHA, fusion_npz=artifact, inputs=bindings, models=model_bindings,
                  analyses=analyses, feature_shift=shifts, mean_vector_difference_rms=vector_differences,
                  priority_scope='MLP r1-chosen K1 per recording; routing flag, not significance',
                  provenance_before=before, provenance_after=after, instrument_sha256_before=script_before,
                  instrument_sha256_after=script_after, csv_rows=len(rows),
                  artifacts=[{'path': str(x), 'size_bytes': x.stat().st_size, 'sha256': pilot.sha(x.read_bytes())} for x in paths[1:]],
                  exclusions='Causal past transition age only; no retiming, fitting, PCM, role, energy or fresh confirmation.')


def diagnostic_main(args, command_args):
    required = ('r1_report', 'r2_report', 'energy_report', 'mlp_report', 'fusion_report', 'r2_metadata_dir', 'output_json', 'output_csv', 'output_npz')
    if not all(getattr(args, name) for name in required): raise ValueError('diagnostic mode requires all report and output paths')
    paths = [Path(pilot.qualifier._output_path(value)) for value in (args.output_json, args.output_csv, args.output_npz)]
    if len(set(paths)) != 3: raise ValueError('duplicate output paths')
    fd = exclusive(paths[0]); started = time.monotonic()
    result = {'schema': 'autorole.locata_boundary_shift_diagnostic.v1', 'complete': False,
              'argv': [str(Path(__file__).absolute()), *command_args], 'source_pcm_opened': False,
              'recording3_opened': False, 'model_training': False}
    try:
        run_diagnostics(args, paths, result)
    except Exception as exc:
        result['terminal_error'] = f'{type(exc).__name__}: {exc}'
    result['elapsed_seconds'] = time.monotonic() - started
    result['peak_rss_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    encoded = (json.dumps(result, sort_keys=True, allow_nan=False) + '\n').encode()
    if result['complete'] and len(encoded) + sum(x.stat().st_size for x in paths[1:]) > 8 * 1024 * 1024:
        result = {'schema': result['schema'], 'complete': False, 'terminal_error': 'output size cap exceeded'}
        encoded = (json.dumps(result, sort_keys=True) + '\n').encode()
    with os.fdopen(fd, 'wb') as f: f.write(encoded)
    return 0 if result['complete'] else 1


def frozen_mean(path, inputs, bindings, data):
    report = json.loads(pilot._read_pinned(path, FUSION_SHA, 256 * 1024))
    if (report.get('schema') != SCHEMA or report.get('complete') is not True or report.get('csv_rows') != 5940
            or report.get('inputs') != inputs or report.get('models') != bindings):
        raise ValueError('frozen mean input or model binding mismatch')
    artifacts = [x for x in report['artifacts'] if x['path'].endswith('.npz')]
    if len(artifacts) != 1: raise ValueError('frozen mean NPZ binding mismatch')
    artifact = artifacts[0]
    raw = pilot._read_pinned(artifact['path'], artifact['sha256'], 8 * 1024 * 1024)
    if len(raw) != artifact['size_bytes']: raise ValueError('frozen mean NPZ size mismatch')
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        if sum(x.file_size for x in z.infolist()) > 8 * 1024 * 1024: raise ValueError('frozen mean NPZ expanded cap')
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        names = {'energy_posterior', 'mlp_posterior', 'energy_oracle', 'mlp_oracle', 'r1_labels', 'r2_labels', 'r1_cuts', 'r2_cuts'}
        if set(z.files) != names or len(z.files) != len(names): raise ValueError('frozen mean NPZ members mismatch')
        saved = {name: z[name] for name in names}
    for s in range(2):
        if not np.array_equal(saved[f'r{s+1}_labels'], data[s]['labels']) or not np.array_equal(saved[f'r{s+1}_cuts'], data[s]['cuts']):
            raise ValueError('frozen mean labels or cuts mismatch')
    return report, artifact, saved


def main(argv=None):
    p = argparse.ArgumentParser()
    modes = p.add_mutually_exclusive_group()
    modes.add_argument('--actual', action='store_true')
    modes.add_argument('--diagnostics', action='store_true')
    p.add_argument('--decoder', choices=('mean', 'confidence_gate', 'certainty_weighted'), default='mean')
    for name in ('r1-report', 'r2-report', 'energy-report', 'mlp-report', 'output-json', 'output-csv', 'output-npz', 'fusion-report', 'r2-metadata-dir'):
        p.add_argument('--' + name)
    command_args = list(sys.argv[1:] if argv is None else argv)
    args = p.parse_args(command_args)
    if args.diagnostics:
        if args.decoder != 'mean': p.error('diagnostics requires mean decoder')
        return diagnostic_main(args, command_args)
    if not args.actual:
        print(json.dumps({'mode': 'dry_run', 'source_read': False})); return 0
    if not all(vars(args)[key] for key in ('r1_report', 'r2_report', 'energy_report', 'mlp_report', 'output_json', 'output_csv', 'output_npz')):
        p.error('actual mode requires all report and output paths')
    if args.decoder != 'mean' and not args.fusion_report: p.error('non-mean decoder requires pinned fusion report')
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
        mean_report = None
        if args.decoder != 'mean':
            mean_report, mean_artifact, mean_arrays = frozen_mean(args.fusion_report, [b1, b2], bindings, [r1, r2])
        summaries = {}
        for method in ('energy', 'mlp'):
            probs = [posterior(x['features'], models[method], method) for x in (r1, r2)]
            if mean_report is not None and not np.array_equal(np.asarray(probs), mean_arrays[method + '_posterior']):
                raise ValueError('frozen mean posterior mismatch')
            summaries[method], rows, masks = analyze(probs, labels, decoder=args.decoder)
            if mean_report is None: arrays[method + '_posterior'] = np.asarray(probs)
            arrays[method + '_oracle'] = masks
            allrows.extend((method,) + row for row in rows)
            for k in (1, 2, 4): summaries[method][str(k)]['fixed_cost'] = cost(k, method)
            for s in range(2):
                local = np.argmax(probs[s], axis=2)
                pairs = [{'nodes': [i, j], 'disagreement': float(np.mean(local[:, i] != local[:, j])),
                          'joint_error': float(np.mean((local[:, i] != labels[s]) & (local[:, j] != labels[s])))}
                         for i, j in itertools.combinations(range(15), 2)]
                full = np.argmax(combine(probs[s], args.decoder), axis=1)
                summaries[method][f'r{s+1}_all15'] = {'metrics': pilot.metrics(labels[s], full), 'cost': cost(15, method),
                    'blocks': [pilot.metrics(labels[s][b], full[b]) for b in np.array_split(np.arange(256), 10)], 'pairs': pairs}
                if mean_report is not None:
                    baseline = np.argmax(combine(probs[s], 'mean'), axis=1)
                    old = pilot.metrics(labels[s], baseline); new = pilot.metrics(labels[s], full)
                    if old['confusion'] != mean_report['summaries'][method][f'r{s+1}_all15']['metrics']['confusion']:
                        raise ValueError('frozen all15 mean score mismatch')
                    summaries[method][f'r{s+1}_all15'].update(mean_decoder=old,
                        delta_macro_f1=new['macro_f1'] - old['macro_f1'], delta_accuracy=new['accuracy'] - old['accuracy'],
                        changed_predictions=int(np.sum(full != baseline)))
            if mean_report is not None:
                for k in (1, 2, 4):
                    for s in range(2):
                        detail = summaries[method][str(k)][f'r{s+1}']
                        prior_group = mean_report['summaries'][method][str(k)]
                        for name, key in [('mean_r1_selected', 'r1_selected_subset'), ('mean_r2_in_sample', 'r2_in_sample_subset')]:
                            subset = prior_group[key]
                            chosen = np.argmax(combine(probs[s][:, subset, :], args.decoder), axis=1).astype(np.uint8)
                            baseline = np.argmax(combine(probs[s][:, subset, :], 'mean'), axis=1)
                            m, old = pilot.metrics(labels[s], chosen), pilot.metrics(labels[s], baseline)
                            prior_name = 'r1_selected' if name == 'mean_r1_selected' else 'r2_in_sample'
                            if old['confusion'] != prior_group[f'r{s+1}']['controls'][prior_name]['confusion']:
                                raise ValueError('frozen mean control score mismatch')
                            if k == 1 and not np.array_equal(chosen, baseline): raise ValueError('K1 decoder parity failure')
                            detail['controls'][name] = {'subset': subset, **m, 'mean_decoder': old,
                                'delta_macro_f1': m['macro_f1'] - old['macro_f1'], 'delta_accuracy': m['accuracy'] - old['accuracy'],
                                'delta_class1_f1': m['per_class_f1'][1] - old['per_class_f1'][1],
                                'changed_predictions': int(np.sum(chosen != baseline)),
                                'blocks': [pilot.metrics(labels[s][b], chosen[b]) for b in np.array_split(np.arange(256), 10)]}
                            arrays[f'{method}_r{s+1}_k{k}_{name}'] = chosen
        arrays.update(r1_labels=labels[0], r2_labels=labels[1], r1_cuts=r1['cuts'], r2_cuts=r2['cuts'])
        with os.fdopen(exclusive(paths[1]), 'w', newline='') as f:
            writer = csv.writer(f); writer.writerow(['model', 'recording', 'k', 'subset', 'accuracy', 'macro_f1', 'f1_class_0', 'f1_class_1', 'f1_class_2', 'confusion']); writer.writerows(allrows)
        with os.fdopen(exclusive(paths[2]), 'wb') as f: np.savez_compressed(f, **arrays)
        if sum(x.stat().st_size for x in paths[1:]) > 8 * 1024 * 1024: raise ValueError('output size cap exceeded')
        after = pilot.provenance()
        instrument_after = pilot.sha(Path(__file__).read_bytes())
        if before != after or instrument_before != instrument_after: raise ValueError('provenance changed during analysis')
        result.update(complete=True, inputs=[b1, b2], models=bindings, summaries=summaries, csv_rows=len(allrows),
                      decoder=args.decoder,
                      instrument_sha256_before=instrument_before, instrument_sha256_after=instrument_after,
                      oracle_cost_scope='All 15 channel outputs and labels are required; no fixed-K acquisition cost is assigned.',
                      small_opportunity_flag={m: all(summaries[m][str(k)]['r2']['oracle_minus_best_static_accuracy'] < .02
                                                        for k in (1, 2, 4)) for m in summaries},
                      provenance_before=before, provenance_after=after,
                      artifacts=[{'path': str(x), 'size_bytes': x.stat().st_size, 'sha256': pilot.sha(x.read_bytes())} for x in paths[1:]],
                      exclusions='No frontend, radio, headers, energy or physical measurements; no legal oracle cost.')
        if mean_report is not None:
            result['mean_fusion_sha256'] = FUSION_SHA; result['mean_posterior_artifact'] = mean_artifact
            result['receiver_extra_work'] = 'Confidence/entropy computation is additional and unmeasured; all K nodes are paid.'
            result['exploratory_positive_flag'] = {method: any(
                (lambda d: d['delta_macro_f1'] > .01 and d['delta_accuracy'] >= 0 and d['delta_class1_f1'] >= 0)(
                    summaries[method][str(k)]['r2']['controls']['mean_r1_selected']) for k in (2, 4)) for method in summaries}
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
