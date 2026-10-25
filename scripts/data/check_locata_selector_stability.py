"""R1-only contiguous-block subset-ranking sensitivity; not outer CV or role evidence."""
import argparse
import csv
import itertools
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/data'))
import run_locata_learned_fusion as learned
import run_locata_linear_convergence as convergence

pilot, fusion, source = learned.pilot, learned.fusion, learned.source
SCHEMA = 'autorole.locata_selector_stability.v1'
HEADS = ('raw_mean', 'linear', 'mean_mlp', 'moment_mlp')
KS = (1, 2, 4)
PARENT_PATHS = {
    'linear': 'outputs/p1r_spatial/locata_learned_fusion_v1/linear.json',
    'mean_mlp': 'outputs/p1r_spatial/locata_learned_fusion_v1/mean_mlp.json',
    'moment_mlp': 'outputs/p1r_spatial/locata_learned_fusion_v1/moment_mlp.json',
}


def blocks(n=256, width=64):
    if n != 256 or width != 64 or n % width: raise ValueError('frozen block partition')
    return tuple(np.arange(start, start + width) for start in range(0, n, width))


def score(labels, probabilities):
    if labels.shape != (len(probabilities),) or np.any(np.bincount(labels, minlength=3) == 0):
        raise ValueError('missing class in ranking scope')
    prediction = probabilities.argmax(axis=1).astype(np.uint8)
    return pilot.metrics(labels, prediction), prediction


def ranked(probabilities, labels, method, models, k, indices):
    if probabilities.shape != (256, 15, 3) or probabilities.dtype != np.float32 or indices.ndim != 1:
        raise ValueError('invalid ranking inputs')
    result = []
    for subset in itertools.combinations(range(15), k):
        p = posterior(probabilities[indices][:, subset, :], method, models)
        metric, prediction = score(labels[indices], p)
        result.append((subset, metric, prediction))
    return sorted(result, key=lambda item: (-item[1]['macro_f1'], -item[1]['accuracy'], item[0]))


def posterior(active, method, models):
    if method == 'raw_mean': return active.mean(axis=1, dtype=np.float64)
    return convergence.probability(active, models[method], method)


def ranked_rawmean(probabilities, labels, k, indices):
    """Compatibility wrapper used by synthetic tie and class-guard tests."""
    return ranked(probabilities, labels, 'raw_mean', {}, k, indices)


def analyze(probabilities, labels, models):
    full = np.arange(256); omitted = blocks(); rows = []; summaries = {}; saved = {}
    for method in HEADS:
        summaries[method] = {}
        for k in KS:
            rankings = [('full', None, full, ranked(probabilities, labels, method, models, k, full))]
            for block_id, block in enumerate(omitted):
                keep = np.setdiff1d(full, block, assume_unique=True)
                rankings.append((f'omit_block_{block_id}', block_id, keep,
                                 ranked(probabilities, labels, method, models, k, keep)))
            full_ranking = rankings[0][3]; winner = full_ranking[0]; full_scores = {subset: metric for subset, metric, _ in full_ranking}
            margin = winner[1]['macro_f1'] - full_ranking[1][1]['macro_f1']
            detail = {'full_winner': list(winner[0]), 'full_best_minus_second_macro_f1': margin,
                      'full_winner_metrics': winner[1], 'omissions': []}
            for scope, block_id, indices, ranking in rankings:
                for rank, (subset, metric, prediction) in enumerate(ranking, 1):
                    rows.append((method, scope, k, rank, '|'.join(map(str, subset)), len(indices),
                                 *np.bincount(labels[indices], minlength=3), metric['accuracy'], metric['macro_f1'],
                                 *metric['per_class_f1'], json.dumps(metric['confusion'])))
                saved[f'{method}_{scope}_k{k}'] = ranking[0][2]
                if block_id is not None:
                    chosen = ranking[0]; full_rank = next(rank for rank, entry in enumerate(ranking, 1) if entry[0] == winner[0])
                    detail['omissions'].append({'block': block_id, 'omitted_start': int(omitted[block_id][0]),
                        'omitted_stop_exclusive': int(omitted[block_id][-1] + 1),
                        'complement_class_counts': np.bincount(labels[indices], minlength=3).tolist(),
                        'winner': list(chosen[0]), 'overlap_fraction': len(set(winner[0]) & set(chosen[0])) / k,
                        'full_score_regret_macro_f1': full_scores[winner[0]]['macro_f1'] - full_scores[chosen[0]]['macro_f1'],
                        'full_winner_rank_on_complement': full_rank})
            summaries[method][str(k)] = detail
    return summaries, rows, saved


def _load_models(args, folds):
    models, bindings = {}, {}
    for head in ('linear', 'mean_mlp', 'moment_mlp'):
        parent, parent_binding = learned.load_head(PARENT_PATHS[head], convergence.PARENTS[head], head, folds)
        fit = getattr(args, head + '_fit_report')
        fit_sha = getattr(args, head + '_fit_sha256')
        model = convergence.load_successor(fit, fit_sha, folds, head)
        if not np.array_equal(model['mean'], parent['mean']) or not np.array_equal(model['std'], parent['std']):
            raise ValueError('successor normalization changed')
        models[head] = model
        report = json.loads(pilot._read_pinned(fit, fit_sha, 256 * 1024))
        bindings[head] = {'kind': 'frozen_successor_head', 'fit_report': str(Path(fit).absolute()),
                          'fit_report_sha256': fit_sha, 'fit_model': report['npz_artifact'],
                          'parent': parent_binding}
    return models, bindings


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--actual', action='store_true'); parser.add_argument('--r1-report')
    parser.add_argument('--fold-report', action='append', default=[]); parser.add_argument('--fold-sha256', action='append', default=[])
    for head in ('linear', 'mean-mlp', 'moment-mlp'):
        parser.add_argument('--' + head + '-fit-report'); parser.add_argument('--' + head + '-fit-sha256')
    for name in ('output-json', 'output-npz', 'output-csv'): parser.add_argument('--' + name)
    command = list(sys.argv[1:] if argv is None else argv); args = parser.parse_args(command)
    if not args.actual:
        print(json.dumps({'mode': 'dry_run', 'source_read': False, 'writes_output': False, 'expected_rows': 29700})); return 0
    values = [args.r1_report, args.output_json, args.output_npz, args.output_csv,
              *args.fold_report, *args.fold_sha256,
              args.linear_fit_report, args.linear_fit_sha256, args.mean_mlp_fit_report, args.mean_mlp_fit_sha256,
              args.moment_mlp_fit_report, args.moment_mlp_fit_sha256]
    if any(value is None for value in values) or len(args.fold_report) != 4 or tuple(args.fold_sha256) != learned.FOLD_SHA:
        parser.error('actual run requires all pinned R1, fold, successor, and output arguments')
    paths = [Path(pilot.qualifier._output_path(value)) for value in (args.output_json, args.output_npz, args.output_csv)]
    if len(set(paths)) != len(paths): raise ValueError('duplicate output paths')
    fd = fusion.exclusive(paths[0]); started = time.monotonic()
    result = {'schema': SCHEMA, 'complete': False, 'argv': command, 'source_pcm_opened': False,
              'recording2_opened': False, 'recording3_opened': False,
              'scope': 'R1-only descriptive selector sensitivity; not outer CV, population inference, or role evidence'}
    try:
        result['resource_gate'] = source._resources(paths[0].parent, 8 * 1024 * 1024)
        before = pilot.provenance(); runner = pilot.sha(Path(__file__).read_bytes())
        learned_sha = pilot.sha(Path(learned.__file__).read_bytes()); convergence_sha = pilot.sha(Path(convergence.__file__).read_bytes()); fusion_sha = pilot.sha(Path(fusion.__file__).read_bytes())
        result.update(provenance_before=before, runner_sha256_before=runner, learned_sha256_before=learned_sha,
                      convergence_sha256_before=convergence_sha, fusion_sha256_before=fusion_sha)
        r1, binding = fusion.load_features(args.r1_report, pilot.PREPARE_SHA, 1); result['input'] = binding
        oof, folds = learned.load_oof(args.fold_report, args.fold_sha256, r1); result['fold_bindings'] = folds
        models, bindings = _load_models(args, folds); summaries, rows, saved = analyze(oof, r1['labels'], models)
        with os.fdopen(fusion.exclusive(paths[2]), 'w', newline='') as stream:
            writer = csv.writer(stream); writer.writerow(['method','scope','k','rank','subset','support','class_0','class_1','class_2','accuracy','macro_f1','f1_0','f1_1','f1_2','confusion']); writer.writerows(rows)
        saved.update(labels=r1['labels'], cuts=r1['cuts'])
        with os.fdopen(fusion.exclusive(paths[1]), 'wb') as stream: np.savez_compressed(stream, **saved)
        result.update(summaries=summaries, csv_rows=len(rows), methods=list(HEADS), ks=list(KS), model_training=False, model_bindings=bindings,
                      npz_artifact={'path': str(paths[1]), 'sha256': pilot.sha(paths[1].read_bytes()), 'size_bytes': paths[1].stat().st_size},
                      csv_artifact={'path': str(paths[2]), 'sha256': pilot.sha(paths[2].read_bytes()), 'size_bytes': paths[2].stat().st_size})
        after = pilot.provenance(); runner_after = pilot.sha(Path(__file__).read_bytes())
        learned_after = pilot.sha(Path(learned.__file__).read_bytes()); convergence_after = pilot.sha(Path(convergence.__file__).read_bytes()); fusion_after = pilot.sha(Path(fusion.__file__).read_bytes())
        result.update(provenance_after=after, runner_sha256_after=runner_after, learned_sha256_after=learned_after,
                      convergence_sha256_after=convergence_after, fusion_sha256_after=fusion_after)
        if before != after or (runner, learned_sha, convergence_sha, fusion_sha) != (runner_after, learned_after, convergence_after, fusion_after): raise ValueError('provenance changed')
        result['complete'] = True
    except Exception as exc:
        result['terminal_error'] = f'{type(exc).__name__}: {exc}'
    result.update(elapsed_seconds=time.monotonic()-started, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    encoded = (json.dumps(result, sort_keys=True, allow_nan=False) + '\n').encode()
    if result['complete'] and len(encoded) + sum(path.stat().st_size for path in paths[1:]) > 8 * 1024 * 1024:
        result.update(complete=False, terminal_error='output size cap exceeded'); encoded = (json.dumps(result, sort_keys=True, allow_nan=False) + '\n').encode()
    with os.fdopen(fd, 'wb') as stream: stream.write(encoded)
    return 0 if result['complete'] else 1


if __name__ == '__main__': raise SystemExit(main())
