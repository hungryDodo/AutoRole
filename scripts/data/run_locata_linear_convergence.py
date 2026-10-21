"""Stationary linear successor on frozen out-of-fold posteriors; not role evidence."""
import argparse
import csv
import json
import itertools
import os
from pathlib import Path
import resource
import re
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/data'))
import run_locata_learned_fusion as learned

pilot, fusion, source = learned.pilot, learned.fusion, learned.source
SCHEMA = 'autorole.locata_linear_convergence.v1'
NONLINEAR_SCHEMA = 'autorole.locata_head_convergence.v2'
PARENTS = {'linear': '9bad847bd7e8c03c3220163d0652c3dc011b9d187c7d19a4ea5e42bb04bedaef',
           'mean_mlp': '190119dd490e3fa83bd3d12a8f51cdb3d9e880a17d9643cb3b5f8cad6b4705b4',
           'moment_mlp': '5ace76e2988874f99183d34db8bc6206ef8614d7b1f6ec36d16c8baecd9db934'}
SHAPES = {'linear': ((4, 3), (3,)), 'mean_mlp': ((4, 28), (28,), (28, 3), (3,)),
          'moment_mlp': ((10, 16), (16,), (16, 3), (3,))}
MACS = {'linear': 12, 'mean_mlp': 196, 'moment_mlp': 208}
PARENT_SHA = '9bad847bd7e8c03c3220163d0652c3dc011b9d187c7d19a4ea5e42bb04bedaef'
OLD_EVAL_SHA = 'b4732812ac9922f12e4ce8539ef361c76d6cb5f2a47a01cf7c311ac7f197d990'
OPTIONS = {'maxiter': 256, 'maxfun': 512, 'maxls': 20, 'ftol': 1e-12, 'gtol': 1e-7}


class ConvergenceError(ValueError):
    def __init__(self, info, trace):
        super().__init__('optimizer did not meet frozen convergence criterion')
        self.info, self.trace = info, trace


def unpack(theta, head):
    shapes = SHAPES[head]; offset = 0; params = []
    if theta.shape != (sum(np.prod(s) for s in shapes),): raise ValueError('parameter shape')
    for shape in shapes:
        size = int(np.prod(shape)); params.append(theta[offset:offset+size].reshape(shape)); offset += size
    return params


def objective(theta, x, labels, weights, head='linear'):
    value, grads, _ = pilot.loss_gradient(x, labels, weights, unpack(theta, head))
    return value, np.concatenate([g.ravel() for g in grads])


def optimize(x, labels, parent, head='linear'):
    import scipy
    from scipy.optimize import minimize
    if scipy.__version__ != '1.16.2': raise ValueError('SciPy 1.16.2 required for frozen optimizer')
    if head not in SHAPES or x.shape != (1024, SHAPES[head][0][0]) or labels.shape != (1024,) or labels.dtype.kind not in 'iu' or np.any(labels > 2):
        raise ValueError('training input shape or labels')
    if not np.isfinite(x).all() or np.any(labels < 0): raise ValueError('training input values')
    counts = np.bincount(labels, minlength=3)
    if np.any(counts == 0): raise ValueError('missing training class')
    if not np.array_equal(parent['mean'], x.mean(axis=0)) or not np.array_equal(parent['std'], np.maximum(x.std(axis=0), 1e-6)):
        raise ValueError('parent training-only normalization mismatch')
    normalized = (x - parent['mean']) / parent['std']; weights = len(labels) / (3 * counts)
    theta = np.concatenate([parent[f'parameter_{i}'].ravel() for i in range(len(SHAPES[head]))]); trace = []
    first, _ = objective(theta, normalized, labels, weights, head)
    def evaluate(t):
        loss, grad = objective(t, normalized, labels, weights, head); trace.append(loss)
        return loss, grad
    result = minimize(evaluate, theta, method='L-BFGS-B', jac=True,
                      options=OPTIONS)
    final, gradient = objective(result.x, normalized, labels, weights, head)
    info = {'method': 'L-BFGS-B', 'scipy_version': scipy.__version__, 'options': OPTIONS,
            'success': bool(result.success), 'status': int(result.status), 'message': str(result.message),
            'iterations': int(result.nit), 'evaluations': int(result.nfev), 'loss_first': first,
            'loss_last': final, 'gradient_infinity': float(np.max(np.abs(gradient)))}
    stationary = bool(result.success and np.isfinite(gradient).all() and info['gradient_infinity'] <= 1e-5 and final < first)
    message = str(result.message).upper()
    capped = bool(head != 'linear' and not result.success and int(result.status) == 1
                  and ('ITERATION' in message or 'EVALUATIONS' in message)
                  and (result.nit >= OPTIONS['maxiter'] or result.nfev >= OPTIONS['maxfun'])
                  and np.isfinite(gradient).all() and final < first)
    info.update(optimization_stationary=stationary, capped_candidate=capped)
    if not stationary and not capped:
        raise ConvergenceError(info, trace)
    arrays = {'mean': parent['mean'], 'std': parent['std'], 'loss_trace': np.asarray(trace), 'gradient': gradient,
              **{f'parameter_{i}': p for i, p in enumerate(unpack(result.x, head))}}
    return arrays, info


def probability(active, model, head='linear'):
    x = (learned.head_features(active, head) - model['mean']) / model['std']
    logits = x @ model['parameter_0'] + model['parameter_1']
    if head != 'linear': logits = np.maximum(logits, 0) @ model['parameter_2'] + model['parameter_3']
    logits -= logits.max(axis=1, keepdims=True)
    p = np.exp(logits); return p / p.sum(axis=1, keepdims=True)


def scores(labels, p):
    if p.shape != (len(labels), 3) or not np.isfinite(p).all(): raise ValueError('invalid probabilities')
    result = pilot.metrics(labels, p.argmax(axis=1))
    result['nll'] = float(-np.log(np.maximum(p[np.arange(len(labels)), labels], 1e-300)).mean())
    result['brier'] = float(np.mean(np.sum((p - np.eye(3)[labels]) ** 2, axis=1)))
    return result


def evaluate(oof, r1, mean_report, saved, model, old_model, old_report, head='linear'):
    probabilities = [oof, saved['mlp_posterior'][1]]; labels = [r1['labels'], saved['r2_labels']]
    rows, summaries, selected = [], {}, {}
    for k in learned.KS:
        groups = []
        for split in range(2):
            entries = []
            for subset in itertools.combinations(range(15), k):
                p = probability(probabilities[split][:, subset, :], model, head); metric = scores(labels[split], p)
                entries.append((subset, metric, p))
                rows.append((split + 1, k, '|'.join(map(str, subset)), metric['accuracy'], metric['macro_f1'],
                             *metric['per_class_f1'], metric['nll'], metric['brier'], json.dumps(metric['confusion'])))
            groups.append(entries)
        own = [fusion.best(group) for group in groups]
        old = tuple(old_report['summaries'][head][str(k)]['own_r1_subset'])
        mean = tuple(range(15)) if k == 15 else tuple(mean_report['summaries']['mlp'][str(k)]['r1_selected_subset'])
        detail = {'own_r1_subset': list(own[0][0]), 'r2_in_sample_subset': list(own[1][0]),
                  'old_linear_r1_subset': list(old), 'frozen_mean_r1_subset': list(mean),
                  'cost': fusion.cost(k, 'mlp'), 'receiver_classifier_macs': MACS[head]}
        if head != 'linear': detail['old_parent_r1_subset'] = detail.pop('old_linear_r1_subset')
        for split in range(2):
            by_subset = {entry[0]: entry for entry in groups[split]}; controls = {}
            for name, subset in [('own_r1', own[0][0]), ('old_linear_r1', old), ('frozen_mean_r1', mean), ('r2_in_sample', own[1][0])]:
                entry = by_subset[subset]; controls[name] = {'subset': list(subset), **entry[1]}
                selected[f'r{split+1}_k{k}_{name}'] = entry[2].argmax(axis=1).astype(np.uint8)
            active = probabilities[split][:, old, :]
            controls['old_linear_on_old_r1'] = scores(labels[split], probability(active, old_model, head))
            controls['mean_on_old_r1'] = scores(labels[split], active.mean(axis=1, dtype=np.float64))
            if head != 'linear':
                controls['old_parent_r1'] = controls.pop('old_linear_r1')
                controls['old_parent_on_old_r1'] = controls.pop('old_linear_on_old_r1')
            detail[f'r{split+1}'] = controls
        summaries[str(k)] = detail
    flag = False
    if head == 'linear':
        for k in (2, 4):
            controls = summaries[str(k)]['r2']; candidate = controls['old_linear_r1']
            flag |= all(candidate['macro_f1'] - controls[name]['macro_f1'] > .01
                        and candidate['accuracy'] >= controls[name]['accuracy']
                        and candidate['per_class_f1'][1] >= controls[name]['per_class_f1'][1]
                        for name in ('old_linear_on_old_r1', 'mean_on_old_r1'))
    return summaries, rows, selected, bool(flag) if head == 'linear' else None


def historical_runner_matches(report):
    expected = report.get('runner_sha256_before')
    if expected == pilot.sha(Path(__file__).read_bytes()): return True
    commit = report.get('provenance_before', {}).get('head')
    if not isinstance(commit, str) or not re.fullmatch(r'[0-9a-f]{40}', commit): return False
    try:
        subprocess.run(['git', 'merge-base', '--is-ancestor', commit, 'HEAD'], cwd=ROOT, check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5)
        blob = subprocess.check_output(['git', 'show', f'{commit}:scripts/data/run_locata_linear_convergence.py'],
                                       cwd=ROOT, stderr=subprocess.DEVNULL, timeout=5)
        return pilot.sha(blob) == expected
    except (OSError, subprocess.SubprocessError): return False


def load_successor(path, sha, folds, head='linear'):
    r = json.loads(pilot._read_pinned(path, sha, 256 * 1024))
    if (r.get('schema') != (SCHEMA if head == 'linear' else NONLINEAR_SCHEMA) or not r.get('complete') or r.get('stage') != 'fit'
            or (head != 'linear' and r.get('head') != head)
            or r.get('parent_sha256') != PARENTS[head] or r.get('fold_bindings') != folds
            or r.get('provenance_before') != r.get('provenance_after')
            or r.get('runner_sha256_before') != r.get('runner_sha256_after')
            or not historical_runner_matches(r)
            or r.get('learned_sha256_before') != r.get('learned_sha256_after')
            or r.get('learned_sha256_before') != pilot.sha(Path(learned.__file__).read_bytes())
            or r.get('fusion_sha256_before') != r.get('fusion_sha256_after')
            or r.get('fusion_sha256_before') != pilot.sha(Path(fusion.__file__).read_bytes())
            or r.get('source_pcm_opened') is not False or r.get('recording2_opened') is not False
            or r.get('recording3_opened') is not False
            or r.get('model_training') is not True or r.get('optimizer', {}).get('method') != 'L-BFGS-B'
            or r['optimizer'].get('scipy_version') != '1.16.2' or r['optimizer'].get('options') != OPTIONS
            or not np.isfinite(r['optimizer']['gradient_infinity'])
            or r['optimizer']['loss_last'] >= r['optimizer']['loss_first']):
        raise ValueError('successor fit report mismatch')
    opt = r['optimizer']
    stationary = bool(opt.get('success') and opt['gradient_infinity'] <= 1e-5)
    message = str(opt.get('message', '')).upper()
    capped = bool(head != 'linear' and not opt.get('success') and opt.get('status') == 1
                  and ('ITERATION' in message or 'EVALUATIONS' in message)
                  and (opt.get('iterations', 0) >= OPTIONS['maxiter'] or opt.get('evaluations', 0) >= OPTIONS['maxfun']))
    if not (stationary or capped): raise ValueError('successor optimization not admissible')
    if head != 'linear' and (opt.get('optimization_stationary') != stationary or opt.get('capped_candidate') != capped):
        raise ValueError('successor optimization labels mismatch')
    a = learned.pinned_npz(r['npz_artifact'])
    shapes = {'mean': (SHAPES[head][0][0],), 'std': (SHAPES[head][0][0],),
              'gradient': (sum(int(np.prod(s)) for s in SHAPES[head]),),
              **{f'parameter_{i}': shape for i, shape in enumerate(SHAPES[head])}}
    if (set(a) != set(shapes) | {'loss_trace'} or any(a[k].shape != v or a[k].dtype != np.float64 or not np.isfinite(a[k]).all() for k, v in shapes.items())
            or np.any(a['std'] <= 0) or a['loss_trace'].ndim != 1 or not np.isfinite(a['loss_trace']).all()
            or (stationary and np.max(np.abs(a['gradient'])) > 1e-5)):
        raise ValueError('successor arrays invalid')
    return a


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--actual', action='store_true'); parser.add_argument('--stage', choices=('fit', 'evaluate'))
    parser.add_argument('--head', choices=tuple(SHAPES), default='linear')
    parser.add_argument('--fold-report', action='append', default=[]); parser.add_argument('--fold-sha256', action='append', default=[])
    for name in ('r1-report', 'parent-report', 'fusion-report', 'old-evaluation', 'fit-report', 'fit-sha256', 'output-json', 'output-npz', 'output-csv'):
        parser.add_argument('--' + name)
    command = list(sys.argv[1:] if argv is None else argv); args = parser.parse_args(command)
    if not args.actual: print(json.dumps({'mode': 'dry_run', 'source_read': False})); return 0
    if (not all((args.stage, args.r1_report, args.parent_report, args.output_json, args.output_npz))
            or len(args.fold_report) != 4 or tuple(args.fold_sha256) != learned.FOLD_SHA
            or (args.stage == 'fit' and any((args.fusion_report, args.old_evaluation, args.fit_report, args.fit_sha256, args.output_csv)))
            or (args.stage == 'evaluate' and not all((args.fusion_report, args.old_evaluation, args.fit_report, args.fit_sha256, args.output_csv)))):
        parser.error('stage requires its pinned inputs and output paths')
    paths = [Path(pilot.qualifier._output_path(v)) for v in [args.output_json, args.output_npz] + ([args.output_csv] if args.stage == 'evaluate' else [])]
    if len(set(paths)) != len(paths): raise ValueError('duplicate output paths')
    fd = fusion.exclusive(paths[0]); start = time.monotonic()
    result = {'schema': SCHEMA if args.head == 'linear' else NONLINEAR_SCHEMA, 'complete': False,
              'stage': args.stage, 'head': args.head, 'argv': command, 'parent_sha256': PARENTS[args.head],
              'source_pcm_opened': False, 'recording2_opened': args.stage == 'evaluate', 'recording3_opened': False,
              'scope': 'exploratory consumed-recording comparison, not independent confirmation or role evidence'}
    try:
        result['resource_gate'] = source._resources(paths[0].parent, 8 * 1024 * 1024)
        before = pilot.provenance(); runner = pilot.sha(Path(__file__).read_bytes()); module = pilot.sha(Path(learned.__file__).read_bytes())
        fusion_sha = pilot.sha(Path(fusion.__file__).read_bytes())
        result.update(provenance_before=before, runner_sha256_before=runner, learned_sha256_before=module, fusion_sha256_before=fusion_sha)
        r1, binding = fusion.load_features(args.r1_report, pilot.PREPARE_SHA, 1); result['input'] = binding
        oof, folds = learned.load_oof(args.fold_report, args.fold_sha256, r1); result['fold_bindings'] = folds
        parent, parent_binding = learned.load_head(args.parent_report, PARENTS[args.head], args.head, folds); result['parent_binding'] = parent_binding
        x, y, subsets = learned.training_examples(oof, r1['labels'], args.head)
        if not np.array_equal(subsets, parent['sampled_subsets']): raise ValueError('parent subset schedule mismatch')
        if args.stage == 'fit':
            arrays, info = optimize(x, y, parent) if args.head == 'linear' else optimize(x, y, parent, args.head)
            result.update(optimizer=info, model_training=True, parameters=sum(a.size for k, a in arrays.items() if k.startswith('parameter_')), classifier_macs=MACS[args.head])
        else:
            model = load_successor(args.fit_report, args.fit_sha256, folds, args.head)
            if not np.array_equal(model['mean'], parent['mean']) or not np.array_equal(model['std'], parent['std']):
                raise ValueError('successor normalization changed')
            mean_report, saved = learned.load_mean(args.fusion_report, r1)
            old_report = json.loads(pilot._read_pinned(args.old_evaluation, OLD_EVAL_SHA, 256 * 1024))
            if old_report.get('schema') != learned.SCHEMA or not old_report.get('complete') or old_report.get('stage') != 'evaluate' or old_report.get('fold_bindings') != folds:
                raise ValueError('old evaluation identity mismatch')
            summaries, rows, arrays, flag = evaluate(oof, r1, mean_report, saved, model, parent, old_report, args.head)
            arrays.update(r1_labels=r1['labels'], r2_labels=saved['r2_labels'], r1_cuts=r1['cuts'], r2_cuts=saved['r2_cuts'])
            with os.fdopen(fusion.exclusive(paths[2]), 'w', newline='') as stream:
                writer = csv.writer(stream); writer.writerow(['recording', 'k', 'subset', 'accuracy', 'macro_f1', 'f1_0', 'f1_1', 'f1_2', 'nll', 'brier', 'confusion']); writer.writerows(rows)
            result.update(summaries=summaries, csv_rows=len(rows), exploratory_transfer_flag=flag,
                          fit_report_sha256=args.fit_sha256, old_evaluation_sha256=OLD_EVAL_SHA,
                          fusion_report_sha256=fusion.FUSION_SHA, model_training=False,
                          metric_definitions={'nll': 'mean natural-log loss per cut', 'brier': 'mean sum of squared error over three classes per cut'})
        with os.fdopen(fusion.exclusive(paths[1]), 'wb') as stream: np.savez_compressed(stream, **arrays)
        result['npz_artifact'] = {'path': str(paths[1]), 'sha256': pilot.sha(paths[1].read_bytes()), 'size_bytes': paths[1].stat().st_size}
        if args.stage == 'evaluate': result['csv_artifact'] = {'path': str(paths[2]), 'sha256': pilot.sha(paths[2].read_bytes()), 'size_bytes': paths[2].stat().st_size}
        after = pilot.provenance(); runner_after = pilot.sha(Path(__file__).read_bytes()); module_after = pilot.sha(Path(learned.__file__).read_bytes())
        fusion_after = pilot.sha(Path(fusion.__file__).read_bytes())
        result.update(provenance_after=after, runner_sha256_after=runner_after, learned_sha256_after=module_after, fusion_sha256_after=fusion_after)
        if before != after or runner != runner_after or module != module_after or fusion_sha != fusion_after: raise ValueError('provenance changed')
        result['complete'] = True
    except Exception as exc:
        result['terminal_error'] = f'{type(exc).__name__}: {exc}'
        if isinstance(exc, ConvergenceError): result.update(optimizer=exc.info, loss_trace=exc.trace)
    result.update(elapsed_seconds=time.monotonic()-start, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    encoded = (json.dumps(result, sort_keys=True, allow_nan=False) + '\n').encode()
    if result['complete'] and len(encoded) + sum(p.stat().st_size for p in paths[1:]) > 8 * 1024 * 1024:
        result.update(complete=False, terminal_error='output size cap exceeded'); encoded = (json.dumps(result, sort_keys=True, allow_nan=False) + '\n').encode()
    with os.fdopen(fd, 'wb') as stream: stream.write(encoded)
    return 0 if result['complete'] else 1


if __name__ == '__main__': raise SystemExit(main())
