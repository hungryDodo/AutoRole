"""Training-only contiguous recording-one crossfit; no source audio or R2."""
import argparse
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/data'))
import analyze_locata_fusion as fusion
import run_locata_activity_pilot as pilot
from autorole.data import locata_audio_source as source

SCHEMA = 'autorole.locata_crossfit_fold.v1'


def fold_indices(fold):
    if isinstance(fold, bool) or not isinstance(fold, (int, np.integer)) or fold not in range(4):
        raise ValueError('fold must be an integer from 0 to 3')
    held = np.array_split(np.arange(256, dtype=np.int64), 4)[fold]
    mask = np.ones(256, dtype=bool)
    mask[held] = False
    return np.flatnonzero(mask), held


def crossfit(data, fold):
    features, labels, cuts = data['features'], data['labels'], data['cuts']
    if (features.shape != (256, 15, 724) or features.dtype != np.float32
            or not np.isfinite(features).all() or labels.shape != (256,) or labels.dtype != np.uint8
            or np.any(labels > 2) or cuts.shape != (256,) or cuts.dtype.kind not in 'iu'
            or np.any(cuts[1:] <= cuts[:-1]) or np.any(cuts[1:] - cuts[:-1] < 9600)):
        raise ValueError('invalid crossfit cohort or overlapping histories')
    train, held = fold_indices(fold)
    counts = np.bincount(labels[train], minlength=3)
    if np.any(counts == 0):
        raise ValueError('crossfit complement lacks a class')
    fitted, details = pilot.fit(features[train], labels[train], 'mlp')
    trace = fitted['loss_trace']
    if (trace.shape != (33,) or not np.isfinite(trace).all() or trace[-1] >= trace[0]
            or details['parameters'] != 23299 or details['epochs'] != 32 or details['seed'] != 81731
            or not np.isfinite(fitted['mean']).all() or not np.isfinite(fitted['std']).all()
            or np.any(fitted['std'] <= 0)
            or any(not np.isfinite(fitted[f'parameter_{i}']).all() for i in range(4))):
        raise ValueError('crossfit model failed recipe or loss gate')
    held_p = fusion.posterior(features[held], fitted, 'mlp')
    if (held_p.shape != (64, 15, 3) or held_p.dtype != np.float32 or not np.isfinite(held_p).all()
            or np.any(held_p < 0) or np.any(held_p > 1)
            or not np.allclose(held_p.sum(axis=2, dtype=np.float64), 1, rtol=0, atol=1e-6)):
        raise ValueError('invalid held posterior')
    predictions = np.argmax(held_p, axis=2).astype(np.uint8)
    arrays = {name: fitted[name] for name in ('mean', 'std', 'loss_trace', 'parameter_0', 'parameter_1', 'parameter_2', 'parameter_3')}
    arrays.update(train_indices=train, held_indices=held, train_cuts=cuts[train], held_cuts=cuts[held],
                  held_labels=labels[held], held_posterior=held_p, held_predictions=predictions)
    labels_held = np.repeat(labels[held], 15)
    summary = {'fold': int(fold), 'train_indices': train.tolist(), 'held_indices': held.tolist(),
               'train_class_counts': counts.tolist(), 'held_class_counts': np.bincount(labels[held], minlength=3).tolist(),
               'train_cuts': cuts[train].tolist(), 'held_cuts': cuts[held].tolist(),
               'train_cut_count': len(train), 'held_cut_count': len(held),
               'loss_first': float(trace[0]), 'loss_last': float(trace[-1]), 'parameters': details['parameters'],
               'epochs': details['epochs'], 'seed': details['seed'], 'shared_weights': True,
               'normalizer_fit': 'training complement only',
               'held_metrics': pilot.metrics(labels_held, predictions.reshape(-1))}
    return arrays, summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--actual', action='store_true')
    parser.add_argument('--fold', type=int, choices=range(4))
    parser.add_argument('--r1-report')
    parser.add_argument('--output-json')
    parser.add_argument('--output-npz')
    command_args = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(command_args)
    if not args.actual:
        print(json.dumps({'mode': 'dry_run', 'source_read': False}))
        return 0
    if args.fold is None or not all((args.r1_report, args.output_json, args.output_npz)):
        parser.error('actual requires fold, r1 report and both output paths')
    out_json = Path(pilot.qualifier._output_path(args.output_json))
    out_npz = Path(pilot.qualifier._output_path(args.output_npz))
    if out_json == out_npz:
        raise ValueError('duplicate output paths')
    fd = fusion.exclusive(out_json)
    start = time.monotonic()
    result = {'schema': SCHEMA, 'complete': False, 'stage': 'crossfit', 'fold': args.fold,
              'argv': [str(Path(__file__).absolute()), *command_args], 'source_pcm_opened': False,
              'recording2_opened': False, 'recording3_opened': False,
              'scope': 'within-recording development resampling; not independent validation or role evidence'}
    try:
        result['resource_gate'] = source._resources(out_json.parent, 8 * 1024 * 1024)
        before = pilot.provenance()
        script_before = pilot.sha(Path(__file__).read_bytes())
        fusion_before = pilot.sha(Path(fusion.__file__).read_bytes())
        result.update(provenance_before=before, runner_sha256_before=script_before, fusion_sha256_before=fusion_before)
        data, binding = fusion.load_features(args.r1_report, pilot.PREPARE_SHA, 1)
        result['input'] = binding
        arrays, summary = crossfit(data, args.fold)
        with os.fdopen(fusion.exclusive(out_npz), 'wb') as stream:
            np.savez_compressed(stream, **arrays)
        raw = out_npz.read_bytes()
        if len(raw) > 8 * 1024 * 1024:
            raise ValueError('output size cap exceeded')
        after = pilot.provenance()
        script_after = pilot.sha(Path(__file__).read_bytes())
        fusion_after = pilot.sha(Path(fusion.__file__).read_bytes())
        result.update(provenance_after=after, runner_sha256_after=script_after, fusion_sha256_after=fusion_after)
        if before != after or script_before != script_after or fusion_before != fusion_after:
            raise ValueError('provenance changed during crossfit')
        result.update(summary, complete=True, input=binding,
                      npz_artifact={'path': str(out_npz), 'sha256': pilot.sha(raw), 'size_bytes': len(raw)},
                      provenance_before=before, provenance_after=after, runner_sha256_before=script_before,
                      runner_sha256_after=script_after, fusion_sha256_before=fusion_before, fusion_sha256_after=fusion_after,
                      recipe='pilot MLP: 32 epochs, Adam 0.003, balanced CE, L2 weights 1e-4, seed 81731')
    except Exception as exc:
        result['terminal_error'] = f'{type(exc).__name__}: {exc}'
    result['elapsed_seconds'] = time.monotonic() - start
    result['peak_rss_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    encoded = (json.dumps(result, sort_keys=True, allow_nan=False) + '\n').encode()
    if result['complete'] and len(encoded) + len(raw) > 8 * 1024 * 1024:
        result = {'schema': SCHEMA, 'complete': False, 'terminal_error': 'output size cap exceeded'}
        encoded = (json.dumps(result, sort_keys=True) + '\n').encode()
    with os.fdopen(fd, 'wb') as stream:
        stream.write(encoded)
    return 0 if result['complete'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
