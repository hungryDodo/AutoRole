import hashlib
import importlib.util
import json
import io
from pathlib import Path
import zipfile

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("locata_pilot", ROOT / "scripts/data/run_locata_activity_pilot.py")
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)

fusion_spec = importlib.util.spec_from_file_location('locata_fusion', ROOT / 'scripts/data/analyze_locata_fusion.py')
fusion = importlib.util.module_from_spec(fusion_spec)
fusion_spec.loader.exec_module(fusion)

crossfit_spec = importlib.util.spec_from_file_location('locata_crossfit', ROOT / 'scripts/data/run_locata_crossfit.py')
crossfit_runner = importlib.util.module_from_spec(crossfit_spec)
crossfit_spec.loader.exec_module(crossfit_runner)

learned_spec = importlib.util.spec_from_file_location('locata_learned', ROOT / 'scripts/data/run_locata_learned_fusion.py')
learned = importlib.util.module_from_spec(learned_spec)
learned_spec.loader.exec_module(learned)

linear_spec = importlib.util.spec_from_file_location('locata_linear_convergence', ROOT / 'scripts/data/run_locata_linear_convergence.py')
linear_convergence = importlib.util.module_from_spec(linear_spec)
linear_spec.loader.exec_module(linear_convergence)


def test_linear_convergence_gradient_and_stationarity():
    pytest.importorskip('scipy')
    rng = np.random.default_rng(214)
    x = rng.normal(size=(1024, 4)); y = (np.arange(1024) % 3).astype(np.uint8)
    x[:, 0] += y
    parent = {'mean': x.mean(axis=0), 'std': np.maximum(x.std(axis=0), 1e-6),
              'parameter_0': np.zeros((4, 3)), 'parameter_1': np.zeros(3)}
    normalized = (x-parent['mean'])/parent['std']; weights = len(y)/(3*np.bincount(y))
    theta = rng.normal(size=15) * .1
    _, grad = linear_convergence.objective(theta, normalized, y, weights)
    for i in range(15):
        delta = np.zeros(15); delta[i] = 1e-6
        numeric = (linear_convergence.objective(theta+delta, normalized, y, weights)[0]
                   - linear_convergence.objective(theta-delta, normalized, y, weights)[0]) / 2e-6
        assert grad[i] == pytest.approx(numeric, abs=1e-8)
    result, info = linear_convergence.optimize(x, y, parent)
    assert info['success'] and info['gradient_infinity'] <= 1e-5 and info['loss_last'] < info['loss_first']
    assert result['parameter_0'].shape == (4, 3)
    with pytest.raises(ValueError, match='normalization'):
        linear_convergence.optimize(x, y, dict(parent, mean=np.zeros(4)))


@pytest.mark.parametrize('head,dimension', [('mean_mlp', 4), ('moment_mlp', 10)])
def test_nonlinear_convergence_gradient_and_capped_candidate(head, dimension, monkeypatch):
    scipy_optimize = pytest.importorskip('scipy.optimize')
    from types import SimpleNamespace
    rng = np.random.default_rng(881)
    x = rng.normal(size=(1024, dimension)); y = (np.arange(1024) % 3).astype(np.uint8)
    parent = {'mean': x.mean(axis=0), 'std': x.std(axis=0)}
    for i, shape in enumerate(linear_convergence.SHAPES[head]): parent[f'parameter_{i}'] = rng.normal(size=shape) * .1
    theta = np.concatenate([parent[f'parameter_{i}'].ravel() for i in range(4)])
    assert theta.size == 227
    z = (x-parent['mean'])/parent['std']; weights = len(y)/(3*np.bincount(y))
    _, grad = linear_convergence.objective(theta, z, y, weights, head)
    for i in (0, 17, 226):
        delta = np.zeros(227); delta[i] = 1e-6
        numeric = (linear_convergence.objective(theta+delta, z, y, weights, head)[0]
                   - linear_convergence.objective(theta-delta, z, y, weights, head)[0]) / 2e-6
        assert grad[i] == pytest.approx(numeric, abs=1e-8)
    def capped(function, initial, **kwargs):
        _, g = function(initial)
        return SimpleNamespace(x=initial-.001*g, success=False, status=1,
                               message='TOTAL NO. OF ITERATIONS REACHED LIMIT', nit=256, nfev=300)
    monkeypatch.setattr(scipy_optimize, 'minimize', capped)
    _, info = linear_convergence.optimize(x, y, parent, head)
    assert info['capped_candidate'] and not info['optimization_stationary'] and not info['success']


def test_nonlinear_historical_runner_identity_rejects_unsafe_commit(monkeypatch):
    runner = linear_convergence
    monkeypatch.setattr(runner.subprocess, 'run', lambda *args, **kwargs: None)
    monkeypatch.setattr(runner.subprocess, 'check_output', lambda *args, **kwargs: b'frozen source')
    report = {'runner_sha256_before': hashlib.sha256(b'frozen source').hexdigest(),
              'provenance_before': {'head': 'a' * 40}}
    assert runner.historical_runner_matches(report)
    report['provenance_before']['head'] = '../unsafe'
    assert not runner.historical_runner_matches(report)
    report['provenance_before']['head'] = 'a' * 40
    report['runner_sha256_before'] = '0' * 64
    assert not runner.historical_runner_matches(report)


def test_linear_convergence_full_synthetic_subset_evaluation():
    y = (np.arange(256) % 3).astype(np.uint8)
    p = np.full((256, 15, 3), .1, dtype=np.float32)
    p[np.arange(256)[:, None], np.arange(15)[None, :], y[:, None]] = .8
    model = {'mean': np.zeros(4), 'std': np.ones(4), 'parameter_0': np.zeros((4, 3)), 'parameter_1': np.zeros(3)}
    saved = {'mlp_posterior': np.stack((p, p)), 'r2_labels': y}
    mean_report = {'summaries': {'mlp': {str(k): {'r1_selected_subset': list(range(15-k, 15))} for k in (1, 2, 4)}}}
    old = {'summaries': {'linear': {str(k): {'own_r1_subset': list(range(k))} for k in learned.KS}}}
    summary, rows, predictions, flag = linear_convergence.evaluate(p, {'labels': y}, mean_report, saved, model, model, old)
    assert len(rows) == 2972 and not flag
    assert summary['2']['old_linear_r1_subset'] == [0, 1] and summary['2']['frozen_mean_r1_subset'] == [13, 14]
    assert summary['2']['cost']['float32_posterior_payload_bytes'] == 24
    assert summary['2']['receiver_classifier_macs'] == 12 and len(predictions) == 32
    assert all(np.isfinite(row[-3:-1]).all() for row in rows)


def test_linear_convergence_rejects_optimizer_failure(monkeypatch):
    scipy_optimize = pytest.importorskip('scipy.optimize')
    from types import SimpleNamespace
    x = np.random.default_rng(9).normal(size=(1024, 4)); y = (np.arange(1024) % 3).astype(np.uint8)
    parent = {'mean': x.mean(axis=0), 'std': x.std(axis=0), 'parameter_0': np.zeros((4, 3)), 'parameter_1': np.zeros(3)}
    def failed(function, theta, **kwargs):
        assert kwargs['options']['maxiter'] == 256 and kwargs['options']['maxfun'] == 512
        return SimpleNamespace(x=theta, success=False, status=1, message='iteration cap', nit=256, nfev=512)
    monkeypatch.setattr(scipy_optimize, 'minimize', failed)
    with pytest.raises(ValueError, match='convergence criterion') as failure:
        linear_convergence.optimize(x, y, parent)
    assert failure.value.info['status'] == 1 and failure.value.info['evaluations'] == 512
    assert failure.value.info['options']['maxls'] == 20


def test_linear_convergence_fit_never_opens_recording2(tmp_path, monkeypatch):
    runner = linear_convergence
    monkeypatch.setattr(runner.pilot.qualifier, '_output_path', lambda value: str(value))
    monkeypatch.setattr(runner.source, '_resources', lambda *args: {})
    monkeypatch.setattr(runner.pilot, 'provenance', lambda: {'head': 'synthetic'})
    labels = (np.arange(256) % 3).astype(np.uint8)
    monkeypatch.setattr(runner.fusion, 'load_features', lambda *args: ({'labels': labels}, {'sha256': 'input'}))
    monkeypatch.setattr(runner.learned, 'load_oof', lambda *args: (np.full((256, 15, 3), 1/3, dtype=np.float32), []))
    _, _, subsets = runner.learned.training_examples(np.full((256, 15, 3), 1/3, dtype=np.float32), labels, 'linear')
    parent = {'sampled_subsets': subsets}
    monkeypatch.setattr(runner.learned, 'load_head', lambda *args: (parent, {'sha256': runner.PARENT_SHA}))
    monkeypatch.setattr(runner.learned, 'load_mean', lambda *args: pytest.fail('fit accessed recording 2'))
    monkeypatch.setattr(runner, 'optimize', lambda *args: ({'parameter_0': np.zeros((4, 3))}, {'success': True}))
    folds = sum((['--fold-report', str(i), '--fold-sha256', sha] for i, sha in enumerate(runner.learned.FOLD_SHA)), [])
    output = tmp_path / 'fit.json'
    args = ['--actual', '--stage', 'fit', '--r1-report', 'fake', '--parent-report', 'fake', *folds,
            '--output-json', str(output), '--output-npz', str(tmp_path / 'fit.npz')]
    assert runner.main(args) == 0
    assert json.loads(output.read_text())['recording2_opened'] is False
    with pytest.raises(FileExistsError): runner.main(args)


@pytest.mark.parametrize('head', ['linear', 'mean_mlp', 'moment_mlp'])
def test_linear_convergence_synthetic_fit_report_and_evaluation_roundtrip(tmp_path, monkeypatch, head):
    runner = linear_convergence
    monkeypatch.setattr(runner.pilot.qualifier, '_output_path', lambda value: str(value))
    monkeypatch.setattr(runner.source, '_resources', lambda *args: {})
    monkeypatch.setattr(runner.pilot, 'provenance', lambda: {'head': 'synthetic'})
    y = (np.arange(256) % 3).astype(np.uint8)
    p = np.full((256, 15, 3), .1, dtype=np.float32)
    p[np.arange(256)[:, None], np.arange(15)[None, :], y[:, None]] = .8
    data = {'labels': y, 'cuts': np.arange(256) * 9600}
    monkeypatch.setattr(runner.fusion, 'load_features', lambda *args: (data, {'sha256': 'input'}))
    monkeypatch.setattr(runner.learned, 'load_oof', lambda *args: (p, []))
    _, _, subsets = runner.learned.training_examples(p, y, head)
    shapes = runner.SHAPES[head]
    parent = {'sampled_subsets': subsets, 'mean': np.zeros(shapes[0][0]), 'std': np.ones(shapes[0][0])}
    parent.update({f'parameter_{i}': np.zeros(shape) for i, shape in enumerate(shapes)})
    def load_parent(path, sha, selected_head, folds):
        assert sha == runner.PARENTS[head] and selected_head == head
        return parent, {'sha256': sha}
    monkeypatch.setattr(runner.learned, 'load_head', load_parent)
    arrays = {k: v for k, v in parent.items() if k != 'sampled_subsets'}
    arrays.update(loss_trace=np.array([2., 1.]), gradient=np.zeros(sum(int(np.prod(s)) for s in shapes)))
    info = {'success': True, 'gradient_infinity': 0., 'loss_first': 2., 'loss_last': 1.,
            'method': 'L-BFGS-B', 'scipy_version': '1.16.2', 'options': runner.OPTIONS}
    if head != 'linear': info.update(optimization_stationary=True, capped_candidate=False)
    if head == 'moment_mlp':
        info.update(success=False, status=1, message='TOTAL NO. OF ITERATIONS REACHED LIMIT',
                    iterations=256, evaluations=300, optimization_stationary=False, capped_candidate=True)
    monkeypatch.setattr(runner, 'optimize', lambda *args: (arrays, info))
    mean = {'summaries': {'mlp': {str(k): {'r1_selected_subset': list(range(k))} for k in (1, 2, 4)}}}
    saved = {'mlp_posterior': np.stack((p, p)), 'r2_labels': y, 'r2_cuts': data['cuts']}
    monkeypatch.setattr(runner.learned, 'load_mean', lambda *args: (mean, saved))
    old = {'schema': runner.learned.SCHEMA, 'complete': True, 'stage': 'evaluate', 'fold_bindings': [],
           'summaries': {head: {str(k): {'own_r1_subset': list(range(k))} for k in runner.learned.KS}}}
    original_read = runner.pilot._read_pinned
    monkeypatch.setattr(runner.pilot, '_read_pinned', lambda path, sha, cap: json.dumps(old).encode()
                        if sha == runner.OLD_EVAL_SHA else original_read(path, sha, cap))
    folds = sum((['--fold-report', str(i), '--fold-sha256', sha] for i, sha in enumerate(runner.learned.FOLD_SHA)), [])
    base = ['--actual', '--head', head, '--r1-report', 'fake', '--parent-report', 'fake', *folds]
    fit = tmp_path / 'fit.json'
    assert runner.main(base + ['--stage', 'fit', '--output-json', str(fit), '--output-npz', str(tmp_path / 'fit.npz')]) == 0
    fit_sha = hashlib.sha256(fit.read_bytes()).hexdigest()
    result = tmp_path / 'evaluation.json'
    args = base + ['--stage', 'evaluate', '--fit-report', str(fit), '--fit-sha256', fit_sha,
                   '--fusion-report', 'fake', '--old-evaluation', 'fake', '--output-json', str(result),
                   '--output-npz', str(tmp_path / 'eval.npz'), '--output-csv', str(tmp_path / 'eval.csv')]
    assert runner.main(args) == 0
    evaluation = json.loads(result.read_text())
    assert evaluation['csv_rows'] == 2972
    assert evaluation['summaries']['2']['receiver_classifier_macs'] == runner.MACS[head]
    if head != 'linear':
        assert evaluation['schema'] == runner.NONLINEAR_SCHEMA and evaluation['exploratory_transfer_flag'] is None
        assert evaluation['summaries']['2']['old_parent_r1_subset'] == [0, 1]
        assert 'old_parent_on_old_r1' in evaluation['summaries']['2']['r2']
        assert runner.load_successor(str(fit), fit_sha, [], head)['parameter_0'].shape == shapes[0]
        with pytest.raises(ValueError, match='fit report mismatch'):
            runner.load_successor(str(fit), fit_sha, [], 'linear')
        bad_label = json.loads(fit.read_text())
        bad_label['optimizer']['optimization_stationary'] = not bad_label['optimizer']['optimization_stationary']
        label_path = tmp_path / 'bad-label.json'; label_path.write_text(json.dumps(bad_label))
        with pytest.raises(ValueError, match='labels mismatch'):
            runner.load_successor(str(label_path), hashlib.sha256(label_path.read_bytes()).hexdigest(), [], head)
    bad = json.loads(fit.read_text()); bad['recording2_opened'] = True
    bad_path = tmp_path / 'bad.json'; bad_path.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match='fit report mismatch'):
        runner.load_successor(str(bad_path), hashlib.sha256(bad_path.read_bytes()).hexdigest(), [], head)
    with pytest.raises(ValueError, match='SHA'):
        runner.load_successor(str(fit), '0' * 64, [], head)
    versions = iter([{'head': 'before'}, {'head': 'after'}])
    monkeypatch.setattr(runner.pilot, 'provenance', lambda: next(versions))
    changed = args[:-6] + ['--output-json', str(tmp_path / 'changed.json'), '--output-npz', str(tmp_path / 'changed.npz'),
                           '--output-csv', str(tmp_path / 'changed.csv')]
    assert runner.main(changed) == 1
    failure = json.loads((tmp_path / 'changed.json').read_text())
    assert not failure['complete'] and 'provenance changed' in failure['terminal_error']


def test_learned_fusion_features_and_fixed_training_subsets():
    active = np.array([[[0.7, 0.2, 0.1], [0.1, 0.3, 0.6]]], dtype=np.float32)
    value = learned.head_features(active, 'moment_mlp')[0]
    np.testing.assert_allclose(value[:3], active.astype(np.float64).mean(axis=1)[0])
    np.testing.assert_allclose(value[3:6], active.max(axis=1)[0])
    np.testing.assert_allclose(value[6:9], active.astype(np.float64).var(axis=1)[0])
    assert value[9] == pytest.approx(np.log(2) / np.log(15))
    np.testing.assert_array_equal(value, learned.head_features(active[:, ::-1], 'moment_mlp')[0])
    invalid = active.copy()
    invalid[0, 0] = [-0.1, 0.5, 0.6]
    with pytest.raises(ValueError, match='posteriors'):
        learned.head_features(invalid, 'linear')
    oof = np.full((256, 15, 3), 1 / 3, dtype=np.float32)
    labels = np.arange(256, dtype=np.uint8) % 3
    x, y, subsets = learned.training_examples(oof, labels, 'linear')
    _, _, other = learned.training_examples(oof, labels, 'moment_mlp')
    assert x.shape == (1024, 4)
    np.testing.assert_array_equal(y, np.repeat(labels, 4))
    np.testing.assert_array_equal(subsets, other)
    for j, k in enumerate(learned.KS):
        assert np.all(subsets[:, j, k:] == -1)
        assert all(len(set(row[:k])) == k for row in subsets[:, j])


@pytest.mark.parametrize('head,dimension,parameters', [('linear', 4, 15), ('mean_mlp', 4, 227), ('moment_mlp', 10, 227)])
def test_learned_fusion_fit_synthetic(head, dimension, parameters):
    rng = np.random.default_rng(44)
    labels = np.arange(1024, dtype=np.uint8) % 3
    features = rng.normal(size=(1024, dimension))
    features[:, 0] += labels * 2
    result = learned.fit_head(features, labels, head)
    assert result['loss_trace'][-1] < result['loss_trace'][0]
    assert sum(value.size for key, value in result.items() if key.startswith('parameter_')) == parameters
    np.testing.assert_allclose(result['mean'], features.mean(axis=0))
    assert learned.model_predict_features(features, head, result).shape == (1024,)
    with pytest.raises(ValueError, match='labels'):
        learned.fit_head(features, np.full(1024, 3), head)


def test_learned_fusion_dry_run_and_fold_pins(capsys):
    assert learned.main([]) == 0
    assert json.loads(capsys.readouterr().out)['source_read'] is False
    with pytest.raises(ValueError, match='pinned'):
        learned.load_oof(['a'] * 4, ['0'] * 4, {})


def test_learned_fusion_synthetic_fit_evaluate_and_guards(tmp_path, monkeypatch):
    labels = (np.arange(256) % 3).astype(np.uint8)
    oof = np.full((256, 15, 3), .1, dtype=np.float32)
    oof[np.arange(256)[:, None], np.arange(15)[None, :], labels[:, None]] = .8
    data = {'labels': labels, 'cuts': np.arange(256) * 9600}
    binding = {'report_sha256': pilot.PREPARE_SHA}
    folds = [{'sha256': sha} for sha in learned.FOLD_SHA]
    monkeypatch.setattr(learned.pilot.qualifier, '_output_path', lambda path: str(path))
    monkeypatch.setattr(learned.source, '_resources', lambda *args: {'accepted': True})
    monkeypatch.setattr(learned.pilot, 'provenance', lambda: {'head': 'synthetic'})
    monkeypatch.setattr(learned.fusion, 'load_features', lambda *args: (data, binding))
    monkeypatch.setattr(learned, 'load_oof', lambda *args: (oof, folds))
    reports = sum((['--fold-report', str(i), '--fold-sha256', sha] for i, sha in enumerate(learned.FOLD_SHA)), [])
    base = ['--actual', '--r1-report', 'synthetic', *reports]
    json_path, npz_path = tmp_path / 'fit.json', tmp_path / 'fit.npz'
    monkeypatch.setattr(learned, 'load_mean', lambda *args: pytest.fail('fit accessed recording 2'))
    assert learned.main(base + ['--stage', 'fit', '--head', 'linear', '--output-json', str(json_path),
                                '--output-npz', str(npz_path)]) == 0
    fit_report = json.loads(json_path.read_text())
    assert fit_report['complete'] and not fit_report['recording2_opened']
    with np.load(npz_path, allow_pickle=False) as fit_arrays:
        assert fit_arrays['sampled_subsets'].shape == (256, 4, 15)
    with pytest.raises(FileExistsError):
        learned.main(base + ['--stage', 'fit', '--head', 'linear', '--output-json', str(json_path),
                             '--output-npz', str(npz_path)])

    mean_report = {'summaries': {'mlp': {str(k): {'r1_selected_subset': list(range(15-k, 15))}
                                         for k in (1, 2, 4)}}}
    saved = {'mlp_posterior': np.stack([oof, oof]), 'r2_labels': labels, 'r2_cuts': data['cuts']}
    monkeypatch.setattr(learned, 'load_mean', lambda *args: (mean_report, saved))
    def synthetic_head(path, sha, head, fold_bindings):
        dim, width = (10, 16) if head == 'moment_mlp' else (4, 28)
        parameters = {'mean': np.zeros(dim), 'std': np.ones(dim)}
        if head == 'linear':
            parameters.update(parameter_0=np.zeros((dim, 3)), parameter_1=np.zeros(3))
        else:
            parameters.update(parameter_0=np.zeros((dim, width)), parameter_1=np.zeros(width),
                              parameter_2=np.zeros((width, 3)), parameter_3=np.zeros(3))
        return parameters, {'report': path, 'sha256': sha}
    monkeypatch.setattr(learned, 'load_head', synthetic_head)
    output = [tmp_path / 'evaluation.json', tmp_path / 'evaluation.npz', tmp_path / 'evaluation.csv']
    args = base + ['--stage', 'evaluate', '--fusion-report', 'synthetic']
    for name in ('linear', 'mean-mlp', 'moment-mlp'):
        args += [f'--{name}-report', name, f'--{name}-sha256', 'fake']
    args += ['--output-json', str(output[0]), '--output-npz', str(output[1]), '--output-csv', str(output[2])]
    assert learned.main(args) == 0
    report = json.loads(output[0].read_text())
    assert report['csv_rows'] == 11888 and not report['exploratory_moment_information_flag']
    assert len(output[2].read_text().splitlines()) == 11889
    group = report['summaries']['linear']['2']
    assert group['own_r1_subset'] == [0, 1] and group['r2_in_sample_subset'] == [0, 1]
    assert group['frozen_mean_r1_subset'] == [13, 14]
    assert group['cost']['history_samples'] == 19200 and group['cost']['float32_posterior_payload_bytes'] == 24
    assert group['receiver_classifier_macs'] == 12
    with np.load(output[1], allow_pickle=False) as arrays:
        np.testing.assert_array_equal(arrays['linear_r1_k1_own_r1'], arrays['linear_r2_k1_frozen_mean_r1'])
        assert 'mlp_posterior' not in arrays


def test_learned_fusion_fit_input_rejects_float_labels():
    with pytest.raises(ValueError, match='training examples'):
        learned.training_examples(np.full((256, 15, 3), 1/3, dtype=np.float32), np.zeros(256), 'linear')


def test_learned_fusion_positive_gate_requires_all_matched_controls():
    base = {'macro_f1': .7, 'accuracy': .7, 'per_class_f1': [.7, .7, .7]}
    better = {'macro_f1': .72, 'accuracy': .7, 'per_class_f1': [.7, .7, .7]}
    summaries = {name: {str(k): {'r2': {'frozen_mean_r1': dict(base)}} for k in (2, 4)}
                 for name in (*learned.HEADS, 'mean')}
    summaries['moment_mlp']['2']['r2']['frozen_mean_r1'] = better
    assert learned.positive_flag(summaries)
    better['per_class_f1'] = [.7, .69, .7]
    assert not learned.positive_flag(summaries)


def test_learned_fusion_head_pin_and_array_validation(monkeypatch):
    report = {'schema': learned.SCHEMA, 'complete': True, 'stage': 'fit', 'head': 'linear', 'epochs': 32,
              'seed': 81733, 'fold_bindings': [], 'source_pcm_opened': False, 'recording2_opened': False,
              'recording3_opened': False, 'provenance_before': {}, 'provenance_after': {},
              'runner_sha256_before': learned.pilot.sha(Path(learned.__file__).read_bytes()),
              'runner_sha256_after': learned.pilot.sha(Path(learned.__file__).read_bytes()), 'npz_artifact': {}}
    arrays = {'mean': np.zeros(4), 'std': np.ones(4), 'loss_trace': np.linspace(2, 1, 33),
              'sampled_subsets': np.zeros((256, 4, 15), dtype=np.int8),
              'train_predictions': np.zeros(1024, dtype=np.uint8),
              'parameter_0': np.zeros((4, 3)), 'parameter_1': np.zeros(3)}
    monkeypatch.setattr(learned.pilot, '_read_pinned', lambda *args: json.dumps(report).encode())
    monkeypatch.setattr(learned, 'pinned_npz', lambda *args: arrays)
    assert learned.load_head('head.json', 'sha', 'linear', [])[0] is arrays
    with pytest.raises(ValueError, match='identity'):
        learned.load_head('head.json', 'sha', 'linear', [{'sha256': 'different'}])
    arrays['parameter_0'] = np.full((4, 3), np.nan)
    with pytest.raises(ValueError, match='arrays'):
        learned.load_head('head.json', 'sha', 'linear', [])


def test_learned_fusion_provenance_failure_keeps_identity(tmp_path, monkeypatch):
    monkeypatch.setattr(learned.pilot.qualifier, '_output_path', lambda path: str(path))
    monkeypatch.setattr(learned.source, '_resources', lambda *args: {'accepted': True})
    values = iter([{'head': 'before'}, {'head': 'after'}])
    monkeypatch.setattr(learned.pilot, 'provenance', lambda: next(values))
    monkeypatch.setattr(learned.fusion, 'load_features', lambda *args: ({'labels': np.arange(256) % 3}, {'sha256': 'input'}))
    monkeypatch.setattr(learned, 'load_oof', lambda *args: (np.full((256, 15, 3), 1/3, dtype=np.float32), []))
    monkeypatch.setattr(learned, 'fit_head', lambda x, y, head: {
        'mean': np.zeros(4), 'std': np.ones(4), 'loss_trace': np.linspace(2, 1, 33),
        'parameter_0': np.zeros((4, 3)), 'parameter_1': np.zeros(3)})
    reports = sum((['--fold-report', str(i), '--fold-sha256', sha] for i, sha in enumerate(learned.FOLD_SHA)), [])
    path = tmp_path / 'failure.json'
    args = ['--actual', '--stage', 'fit', '--head', 'linear', '--r1-report', 'fake', *reports,
            '--output-json', str(path), '--output-npz', str(tmp_path / 'failure.npz')]
    assert learned.main(args) == 1
    result = json.loads(path.read_text())
    assert not result['complete'] and 'provenance changed' in result['terminal_error']
    assert result['input']['sha256'] == 'input' and result['provenance_before'] != result['provenance_after']
    assert result['runner_sha256_before'] == result['runner_sha256_after']


def test_crossfit_train_only_normalizer_and_held_poison():
    rng = np.random.default_rng(3)
    labels = np.arange(256, dtype=np.uint8) % 3
    features = rng.normal(size=(256, 15, 724)).astype(np.float32)
    features[:, :, 0] += labels[:, None] * 2
    data = {'features': features, 'labels': labels, 'cuts': np.arange(256, dtype=np.int64) * 12000}
    train, held = crossfit_runner.fold_indices(0)
    first, summary = crossfit_runner.crossfit(data, 0)
    altered = dict(data, features=features.copy())
    altered['features'][held] += 500
    second, _ = crossfit_runner.crossfit(altered, 0)
    assert len(train) == 192 and len(held) == 64 and summary['train_class_counts'] == [64, 64, 64]
    for key in ('mean', 'std', 'loss_trace', 'parameter_0', 'parameter_1', 'parameter_2', 'parameter_3'):
        np.testing.assert_array_equal(first[key], second[key])
    np.testing.assert_allclose(first['mean'], features[train].reshape(-1, 724).astype(np.float64).mean(axis=0))
    assert first['held_posterior'].shape == (64, 15, 3)
    assert len(set(np.concatenate([crossfit_runner.fold_indices(i)[1] for i in range(4)]))) == 256
    with pytest.raises(ValueError, match='fold'): crossfit_runner.fold_indices(True)
    with pytest.raises(ValueError, match='lacks a class'):
        crossfit_runner.crossfit(dict(data, labels=np.zeros(256, dtype=np.uint8)), 0)
    with pytest.raises(ValueError, match='overlapping'):
        crossfit_runner.crossfit(dict(data, cuts=np.arange(256, dtype=np.int64)), 0)
    unsigned_cuts = data['cuts'].astype(np.uint64)
    unsigned_cuts[0] = 12000
    unsigned_cuts[1] = 0
    with pytest.raises(ValueError, match='overlapping'):
        crossfit_runner.crossfit(dict(data, cuts=unsigned_cuts), 0)


def test_crossfit_rejects_negative_sum_one_posterior(monkeypatch):
    data = {'features': np.zeros((256, 15, 724), dtype=np.float32),
            'labels': np.arange(256, dtype=np.uint8) % 3,
            'cuts': np.arange(256, dtype=np.int64) * 12000}
    fitted = {'mean': np.zeros(724), 'std': np.ones(724), 'loss_trace': np.linspace(2, 1, 33)}
    fitted.update({f'parameter_{i}': np.zeros(1) for i in range(4)})
    details = {'parameters': 23299, 'epochs': 32, 'seed': 81731}
    monkeypatch.setattr(crossfit_runner.pilot, 'fit', lambda *args: (fitted, details))
    invalid = np.empty((64, 15, 3), dtype=np.float32)
    invalid[:] = [-0.25, 0.5, 0.75]
    monkeypatch.setattr(crossfit_runner.fusion, 'posterior', lambda *args: invalid)
    with pytest.raises(ValueError, match='held posterior'):
        crossfit_runner.crossfit(data, 0)


def test_crossfit_cli_dry_failure_and_exclusivity(tmp_path, monkeypatch, capsys):
    assert crossfit_runner.main([]) == 0 and 'dry_run' in capsys.readouterr().out
    monkeypatch.setattr(crossfit_runner.source, '_resources', lambda *args: {'synthetic': True})
    output = tmp_path / 'fold.json'; arrays = tmp_path / 'fold.npz'
    args = ['--actual', '--fold', '0', '--r1-report', str(tmp_path / 'missing'),
            '--output-json', str(output), '--output-npz', str(arrays)]
    assert crossfit_runner.main(args) == 1
    result = json.loads(output.read_text())
    assert not result['complete'] and not result['recording2_opened'] and not arrays.exists()
    with pytest.raises(ValueError, match='output'): crossfit_runner.main(args)


@pytest.mark.parametrize('changed', [False, True])
def test_crossfit_provenance_and_output_binding(tmp_path, monkeypatch, changed):
    monkeypatch.setattr(crossfit_runner.source, '_resources', lambda *args: {'synthetic': True})
    monkeypatch.setattr(crossfit_runner.fusion, 'load_features', lambda *args: ({}, {'synthetic': True}))
    monkeypatch.setattr(crossfit_runner, 'crossfit', lambda *args: ({'held_predictions': np.zeros((64, 15), np.uint8)}, {}))
    states = iter([{'head': 'before'}, {'head': 'after' if changed else 'before'}])
    monkeypatch.setattr(crossfit_runner.pilot, 'provenance', lambda: next(states))
    output = tmp_path / 'fold.json'; arrays = tmp_path / 'fold.npz'
    args = ['--actual', '--fold', '1', '--r1-report', 'synthetic', '--output-json', str(output), '--output-npz', str(arrays)]
    assert crossfit_runner.main(args) == int(changed)
    result = json.loads(output.read_text())
    assert result['complete'] is (not changed)
    if changed:
        assert 'provenance changed' in result['terminal_error']
    else:
        raw = arrays.read_bytes()
        assert result['npz_artifact'] == {
            'path': str(arrays), 'sha256': hashlib.sha256(raw).hexdigest(),
            'size_bytes': len(raw),
        }
    assert result['input'] == {'synthetic': True}
    assert result['provenance_before'] == {'head': 'before'}
    assert result['provenance_after'] == {'head': 'after' if changed else 'before'}
    assert result['runner_sha256_before'] == result['runner_sha256_after']
    assert result['fusion_sha256_before'] == result['fusion_sha256_after']


def test_crossfit_fit_failure_preserves_established_identity(tmp_path, monkeypatch):
    monkeypatch.setattr(crossfit_runner.source, '_resources', lambda *args: {'synthetic': True})
    monkeypatch.setattr(crossfit_runner.pilot, 'provenance', lambda: {'head': 'before'})
    monkeypatch.setattr(crossfit_runner.fusion, 'load_features', lambda *args: ({}, {'input_sha256': 'synthetic'}))
    def fail(*args):
        raise ValueError('synthetic fit failure')
    monkeypatch.setattr(crossfit_runner, 'crossfit', fail)
    output = tmp_path / 'fold.json'; arrays = tmp_path / 'fold.npz'
    args = ['--actual', '--fold', '1', '--r1-report', 'synthetic', '--output-json', str(output), '--output-npz', str(arrays)]
    assert crossfit_runner.main(args) == 1
    report = json.loads(output.read_text())
    assert not report['complete'] and report['input'] == {'input_sha256': 'synthetic'}
    assert report['provenance_before'] == {'head': 'before'}
    assert len(report['runner_sha256_before']) == len(report['fusion_sha256_before']) == 64
    assert not arrays.exists()


def test_fusion_subset_arithmetic_ties_oracle_and_cost():
    p = np.array([[[.8, .1, .1], [.1, .8, .1], [.1, .1, .8]],
                  [[.1, .8, .1], [.8, .1, .1], [.1, .1, .8]]], dtype=np.float32)
    y = np.array([0, 1], dtype=np.uint8)
    rows = fusion.enumerate_subsets(p, y, (1, 2))
    for subset, metric, prediction in rows[2]:
        expected = np.argmax((p[:, subset[0]].astype(np.float64) + p[:, subset[1]]) / 2, axis=1)
        np.testing.assert_array_equal(prediction, expected)
        assert metric == pilot.metrics(y, expected)
    assert fusion.best(rows[2])[0] == (0, 2)
    ties = fusion.enumerate_subsets(np.full((2, 3, 3), 1 / 3, dtype=np.float32), y, (2,))
    assert fusion.best(ties[2])[0] == (0, 1)
    summary, csvrows, oracle = fusion.analyze([p, p], [y, y], (1, 2))
    assert len(csvrows) == 12 and oracle.shape == (2, 2, 2)
    assert summary['1']['r1']['oracle_correct'] == 2
    assert fusion.cost(4, 'mlp')['float32_posterior_payload_bytes'] == 48
    assert fusion.cost(4, 'mlp')['classifier_macs'] == 4 * 23264
    p[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match='posterior'): fusion.enumerate_subsets(p, y, (1,))
    valid = np.full((2, 3, 3), 1 / 3, dtype=np.float32)
    for invalid_labels in (np.array([0.0, 1.0]), np.array([0, 3])):
        with pytest.raises(ValueError, match='posterior'): fusion.enumerate_subsets(valid, invalid_labels, (1,))
    for bad_k in (0, True, 1.0):
        with pytest.raises(ValueError, match='posterior'): fusion.enumerate_subsets(valid, y, (bad_k,))
    valid[0, 0] = 0
    with pytest.raises(ValueError, match='posterior'): fusion.enumerate_subsets(valid, y, (1,))


def test_fusion_direct_decoders_confidence_entropy_and_k1_parity():
    p = np.array([[[.8, .1, .1], [.1, .8, .1]], [[1., 0., 0.], [1/3, 1/3, 1/3]],
                  [[1/3, 1/3, 1/3], [1/3, 1/3, 1/3]], [[0., 0., 0.], [0., 0., 0.]]], np.float32)
    gate = fusion.combine(p, 'confidence_gate')
    np.testing.assert_array_equal(gate[0], p[0, 0])
    weighted = fusion.combine(p, 'certainty_weighted')
    np.testing.assert_allclose(weighted[1], p[1, 0], atol=1e-7)
    np.testing.assert_allclose(weighted[2], p[2, 0], atol=1e-7)
    np.testing.assert_array_equal(weighted[3], [0, 0, 0])
    for decoder in ('confidence_gate', 'certainty_weighted'):
        np.testing.assert_allclose(fusion.combine(p[:, :1], decoder), fusion.combine(p[:, :1], 'mean'), atol=1e-14)
    with pytest.raises(ValueError, match='decoder'): fusion.combine(p, 'unknown')


def test_fusion_nonmean_guards_and_pinned_mean_mismatch(tmp_path, monkeypatch):
    with pytest.raises(SystemExit): fusion.main(['--diagnostics', '--decoder', 'confidence_gate'])
    with pytest.raises(SystemExit):
        fusion.main(['--actual', '--decoder', 'certainty_weighted', '--r1-report', 'r1', '--r2-report', 'r2',
                     '--energy-report', 'e', '--mlp-report', 'm', '--output-json', 'a', '--output-csv', 'b', '--output-npz', 'c'])
    fake = {'schema': fusion.SCHEMA, 'complete': True, 'csv_rows': 5940, 'inputs': [], 'models': {}}
    monkeypatch.setattr(fusion.pilot, '_read_pinned', lambda *args: json.dumps(fake).encode())
    with pytest.raises(ValueError, match='binding mismatch'): fusion.frozen_mean('fake', [{'different': True}], {}, [])


def test_fusion_dry_run_and_exclusive_failure(tmp_path, monkeypatch, capsys):
    assert fusion.main([]) == 0 and 'dry_run' in capsys.readouterr().out
    monkeypatch.setattr(fusion.pilot, 'fit', lambda *a, **k: pytest.fail('must not fit'))
    out = tmp_path / 'result.json'; csvpath = tmp_path / 'rows.csv'; npz = tmp_path / 'arrays.npz'
    args = ['--actual', '--r1-report', 'missing', '--r2-report', 'missing', '--energy-report', 'missing',
            '--mlp-report', 'missing', '--output-json', str(out), '--output-csv', str(csvpath), '--output-npz', str(npz)]
    assert fusion.main(args) == 1
    assert json.loads(out.read_text())['complete'] is False
    with pytest.raises(ValueError, match='output'): fusion.main(args)


def test_fusion_rejects_unpinned_input(tmp_path):
    report = tmp_path / 'report.json'; report.write_text('{}')
    with pytest.raises(ValueError, match='SHA'): fusion.load_features(report, '0' * 64, 1)


def test_fusion_accepts_pinned_report_larger_than_64k(tmp_path):
    endpoints = np.arange(12000, 3006464, 960, dtype=np.int64)
    ids = np.linspace(0, len(endpoints) - 1, 256, dtype=np.int64)
    array_path = tmp_path / 'selection.npz'
    np.savez_compressed(array_path, features=np.zeros((256, 15, 724), np.float32),
                        labels=np.zeros(256, np.uint8), endpoint_indices=ids, cuts=endpoints[ids],
                        energy_predictions=np.zeros((256, 15), np.uint8), mlp_predictions=np.zeros((256, 15), np.uint8))
    raw = array_path.read_bytes()
    report = {'schema': pilot.SCHEMA, 'stage': 'selection', 'complete': True, 'recording3_opened': False,
              'source_recording': pilot.R2_RECORDING, 'padding': 'x' * 70000,
              'npz_artifact': {'path': str(array_path), 'sha256': pilot.sha(raw), 'size_bytes': len(raw)}}
    report_path = tmp_path / 'selection.json'; report_path.write_text(json.dumps(report))
    loaded, _ = fusion.load_features(report_path, pilot.sha(report_path.read_bytes()), 2)
    assert loaded['features'].shape == (256, 15, 724) and report_path.stat().st_size > 65536


@pytest.mark.parametrize('decoder', ['mean', 'confidence_gate', 'certainty_weighted'])
def test_fusion_synthetic_stage_has_all_candidates_and_stable_provenance(tmp_path, monkeypatch, decoder):
    data = {'features': np.zeros((256, 15, 724), dtype=np.float32),
            'labels': np.arange(256, dtype=np.uint8) % 3, 'cuts': np.arange(256)}
    monkeypatch.setattr(fusion, 'load_features', lambda *args: (data, {'synthetic': True}))
    monkeypatch.setattr(fusion.pilot, 'provenance', lambda: {'head': 'synthetic'})
    monkeypatch.setattr(fusion.source, '_resources', lambda *args: {'synthetic': True})
    monkeypatch.setattr(fusion.pilot, 'fit', lambda *args: pytest.fail('must not fit'))
    def model(_, __, method):
        parameters = {'mean': np.zeros(724), 'std': np.ones(724),
                      'parameter_0': np.zeros((4 if method == 'energy' else 724, 3 if method == 'energy' else 32)),
                      'parameter_1': np.zeros(3 if method == 'energy' else 32)}
        if method == 'mlp': parameters.update(parameter_2=np.zeros((32, 3)), parameter_3=np.zeros(3))
        return parameters, {'synthetic': True}
    monkeypatch.setattr(fusion.pilot, 'load_frozen_model', model)
    if decoder != 'mean':
        probs = np.full((2, 256, 15, 3), 1 / 3, dtype=np.float32)
        prior = {}
        for method in ('energy', 'mlp'):
            prior[method], _, _ = fusion.analyze(probs, [data['labels'], data['labels']])
            for s in range(2):
                prior[method][f'r{s+1}_all15'] = {'metrics': pilot.metrics(data['labels'], np.zeros(256, dtype=int))}
        monkeypatch.setattr(fusion, 'frozen_mean', lambda *args: ({'summaries': prior}, {'synthetic': True},
                              {'energy_posterior': probs, 'mlp_posterior': probs}))
    paths = [tmp_path / name for name in ('result.json', 'rows.csv', 'arrays.npz')]
    args = ['--actual', '--r1-report', 'synthetic', '--r2-report', 'synthetic', '--energy-report', 'synthetic',
            '--mlp-report', 'synthetic', '--output-json', str(paths[0]), '--output-csv', str(paths[1]), '--output-npz', str(paths[2])]
    if decoder != 'mean': args += ['--decoder', decoder, '--fusion-report', 'synthetic']
    assert fusion.main(args) == 0
    result = json.loads(paths[0].read_text())
    assert result['csv_rows'] == 5940 and result['provenance_before'] == result['provenance_after']
    assert result['instrument_sha256_before'] == result['instrument_sha256_after']
    assert result['resource_gate'] == {'synthetic': True} and result['argv'][1:] == args
    assert 'f1_class_0,f1_class_1,f1_class_2' in paths[1].read_text().splitlines()[0]
    assert len(paths[1].read_text().splitlines()) == 5941
    assert result['summaries']['energy']['4']['r2_in_sample_subset'] == [0, 1, 2, 3]
    assert result['decoder'] == decoder
    with np.load(paths[2], allow_pickle=False) as z:
        assert ('energy_posterior' in z.files) == (decoder == 'mean')
    if decoder != 'mean':
        assert result['summaries']['mlp']['1']['r2']['controls']['mean_r1_selected']['changed_predictions'] == 0
        assert not result['exploratory_positive_flag']['mlp']


def test_boundary_transition_age_is_causal_and_bins_are_left_closed():
    target = np.zeros(13000, dtype=np.uint8); target[100:]=1; target[12000:]=2
    cuts = np.array([0, 100, 2019, 2020, 9699, 9700], dtype=np.int64)
    transitions, ages, bins = fusion.transition_age(target, cuts)
    assert transitions.tolist() == [100, 12000]
    assert ages.tolist() == [-1, 0, 1919, 1920, 9599, 9600]
    assert bins.tolist() == [0, 1, 1, 2, 2, 3]
    poisoned = target.copy(); poisoned[10000:] = 0
    np.testing.assert_array_equal(fusion.transition_age(poisoned, cuts)[1], ages)
    for bad_target, bad_cuts in [(target.astype(float), cuts), (target, cuts.astype(float)),
                                  (target, np.array([-1])), (target.reshape(1, -1), cuts),
                                  (target, cuts.reshape(1, -1))]:
        with pytest.raises(ValueError, match='transition'): fusion.transition_age(bad_target, bad_cuts)


def test_boundary_slices_classmix_empty_and_zero_error():
    y = np.array([0, 1, 2, 0, 1, 2], dtype=np.uint8)
    pred = y.copy(); bins = np.array([1, 1, 1, 3, 3, 3], dtype=np.uint8)
    values = fusion.diagnostic_slices(y, pred, bins, np.ones(6, dtype=bool))
    assert values['mid200']['metrics'] is None and values['mid200']['standardized_error'] is None
    assert values['near_under200']['standardized_error'] == 0
    assert values['stable200plus']['oracle_recoverable_errors'] == 0
    assert values['stable200plus']['oracle_unavailable_errors'] == 0
    assert fusion.priority(values['near_under200'], values['stable200plus'], 0, [2, 2, 2]) == 'insufficient'
    missing = fusion.slice_metrics(y[:2], pred[:2])
    assert fusion.standardized_error(missing, [2, 2, 2]) is None
    confidence = fusion.confidence_summary(y, pred, np.ones(6))
    assert confidence['0']['wrong']['mean'] is None
    y = np.tile(np.arange(3, dtype=np.uint8), 16)
    pred = y.copy(); pred[:16] = (pred[:16] + 1) % 3
    values = fusion.diagnostic_slices(y, pred, np.array([1] * 24 + [3] * 24, np.uint8))
    assert fusion.priority(values['near_under200'], values['stable200plus'], 16, [16, 16, 16]) == 'boundary_dominant'
    mono = fusion.diagnostic_slices(np.repeat(y, 15), np.repeat(pred, 15),
                                    np.repeat(np.array([1] * 24 + [3] * 24, np.uint8), 15), observations_per_cut=15)
    assert mono['near40']['support'] == 360 and mono['near40']['unique_timecuts'] == 24
    assert mono['near40']['class_counts_timecuts'] == [8, 8, 8]
    shift = fusion.feature_shift(np.zeros((2, 15, 724), np.float32), np.array([0, 1]), np.zeros(724), np.ones(724))
    assert shift['energy4']['all']['feature_values'] == 120
    assert shift['energy4']['all']['per_channel'][0]['feature_values'] == 8


def test_boundary_mode_exclusive_and_pinned_failure(tmp_path, monkeypatch):
    with pytest.raises(SystemExit): fusion.main(['--actual', '--diagnostics'])
    monkeypatch.setattr(fusion.source, '_resources', lambda *args: {'synthetic': True})
    monkeypatch.setattr(fusion.pilot, 'provenance', lambda: {'head': 'synthetic'})
    paths = [tmp_path / name for name in ('result.json', 'rows.csv', 'arrays.npz')]
    args = ['--diagnostics', '--r1-report', 'missing', '--r2-report', 'missing', '--energy-report', 'missing',
            '--mlp-report', 'missing', '--fusion-report', 'missing', '--r2-metadata-dir', 'missing',
            '--output-json', str(paths[0]), '--output-csv', str(paths[1]), '--output-npz', str(paths[2])]
    assert fusion.main(args) == 1
    assert json.loads(paths[0].read_text())['complete'] is False
    assert not paths[1].exists() and not paths[2].exists()


def test_boundary_synthetic_stage_rejects_changed_provenance(tmp_path, monkeypatch):
    y = np.arange(256, dtype=np.uint8) % 3
    data = {'features': np.zeros((256, 15, 724), np.float32), 'labels': y, 'cuts': np.arange(256)}
    probs = np.full((2, 256, 15, 3), 1 / 3, dtype=np.float32)
    summaries, masks = {}, {}
    for method in ('energy', 'mlp'):
        summaries[method], _, masks[method] = fusion.analyze(probs, [y, y])
        for s in range(2):
            summaries[method][f'r{s+1}_all15'] = {'metrics': pilot.metrics(y, np.zeros(256, dtype=int))}
    saved = io.BytesIO()
    np.savez_compressed(saved, energy_posterior=probs, mlp_posterior=probs,
                        energy_oracle=masks['energy'], mlp_oracle=masks['mlp'],
                        r1_labels=y, r2_labels=y, r1_cuts=data['cuts'], r2_cuts=data['cuts'])
    raw = saved.getvalue()
    artifact = {'path': '/synthetic.npz', 'sha256': pilot.sha(raw), 'size_bytes': len(raw)}
    report = {'complete': True, 'schema': fusion.SCHEMA, 'csv_rows': 5940, 'artifacts': [artifact], 'summaries': summaries}
    monkeypatch.setattr(fusion.pilot, '_read_pinned', lambda path, sha, cap: json.dumps(report).encode() if path == 'fusion' else raw)
    monkeypatch.setattr(fusion, 'load_features', lambda *args: (data, {'synthetic': True}))
    monkeypatch.setattr(fusion.pilot, 'load_frozen_model', lambda *args: ({'mean': np.zeros(724), 'std': np.ones(724)}, {}))
    monkeypatch.setattr(fusion.pilot.qualifier, 'load_labels', lambda: [y, np.zeros_like(y)])
    monkeypatch.setattr(fusion.pilot.qualifier, 'load_recording2_labels', lambda _: [y, np.zeros_like(y)])
    monkeypatch.setattr(fusion.source, '_resources', lambda *args: {'synthetic': True})
    seen = iter([{'head': 'before'}, {'head': 'changed'}])
    monkeypatch.setattr(fusion.pilot, 'provenance', lambda: next(seen))
    paths = [tmp_path / name for name in ('result.json', 'rows.csv', 'arrays.npz')]
    args = ['--diagnostics', '--r1-report', 'r1', '--r2-report', 'r2', '--energy-report', 'e', '--mlp-report', 'm',
            '--fusion-report', 'fusion', '--r2-metadata-dir', 'dir', '--output-json', str(paths[0]),
            '--output-csv', str(paths[1]), '--output-npz', str(paths[2])]
    assert fusion.main(args) == 1
    report = json.loads(paths[0].read_text())
    assert not report['complete'] and 'provenance changed' in report['terminal_error']


def test_cohort_boundaries():
    ids, cuts = pilot.cohort()
    endpoints = np.arange(12000, pilot.front.FRAMES, 960)
    assert len(endpoints) == 2975 and len(ids) == len(np.unique(ids)) == 256
    assert (ids[0], ids[-1]) == (0, 2974)
    np.testing.assert_array_equal(cuts, endpoints[ids])


def _selection_model(tmp_path, method):
    shapes = [(4, 3), (3,)] if method == 'energy' else [(724, 32), (32,), (32, 3), (3,)]
    arrays = {'mean': np.zeros(724), 'std': np.ones(724), 'predictions': np.zeros((256, 15), dtype=np.uint8), 'loss_trace': np.ones(33)}
    arrays.update({f'parameter_{i}': np.zeros(shape) for i, shape in enumerate(shapes)})
    path = tmp_path / f'{method}.npz'; np.savez_compressed(path, **arrays); raw = path.read_bytes()
    report = {'schema': pilot.SCHEMA, 'stage': method, 'method': method, 'complete': True,
              'source_recording': pilot.RECORDING, 'shared_weights': True, 'shared_normalizer': True,
              'provenance_unchanged': True, 'epochs': 32, 'seed': 81731, 'prepare_report_sha256': pilot.PREPARE_SHA,
              'parameters': int(sum(np.prod(s) for s in shapes)), 'npz_artifact': {'path': str(path), 'sha256': pilot.sha(raw), 'size_bytes': len(raw)}}
    report_path = tmp_path / f'{method}.json'; report_path.write_text(json.dumps(report))
    return report_path, pilot.sha(report_path.read_bytes()), report


def test_selection_frozen_models_and_causal_cuts(tmp_path, monkeypatch):
    energy, energy_sha, _ = _selection_model(tmp_path, 'energy')
    mlp, mlp_sha, _ = _selection_model(tmp_path, 'mlp')
    monkeypatch.setattr(pilot, 'FROZEN_MODEL_SHA', {'energy': energy_sha, 'mlp': mlp_sha})
    wave = tmp_path / 'source.wav'; verification = tmp_path / 'verified.json'; qualpath = tmp_path / 'qualification.json'
    qualification = {'complete': True, 'source_recording': pilot.R2_RECORDING, 'pcm_samples_decoded': True,
                     'features_computed': True, 'model_training': False, 'frames': 3006464, 'channels': 15,
                     'model_evaluation': False, 'selection_audio_opened': True, 'selection_labels_accessed': True, 'recording3_opened': False,
                     'channel_min': [0.0]*15, 'channel_max': [0.0]*15, 'channel_rms': [0.0]*15,
                     'sample_rate_hz': 48000, 'verification_report_path': str(verification), 'verification_report_sha256': 'b'*64,
                     'wave_path': str(wave), 'wave_sha256': 'c'*64, 'activity_metadata_sha256': pilot.qualifier.R2_METADATA_QUALIFICATION_SHA}
    qualpath.write_text(json.dumps(qualification)); seen = []
    class FakeReader:
        wave_sha256 = 'c'*64
        def __init__(self, *args, **kwargs): assert kwargs['recording'] == 2
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def history(self, cut, channels):
            seen.append(cut); assert tuple(channels) == tuple(range(15)); return np.zeros((9600, 15))
    monkeypatch.setattr(pilot.front, 'VerifiedLocataWave', FakeReader)
    monkeypatch.setattr(pilot.front, 'activity_features', lambda history: np.zeros(724, dtype=np.float32))
    monkeypatch.setattr(pilot.qualifier, 'load_recording2_labels', lambda _: [np.zeros(3006464, dtype=np.uint8), np.ones(3006464, dtype=np.uint8)])
    monkeypatch.setattr(pilot, 'fit', lambda *a, **k: pytest.fail('selection must not fit'))
    arrays, details = pilot.selection(wave, verification, 'b'*64, qualpath, pilot.sha(qualpath.read_bytes()), 'unused', energy, energy_sha, mlp, mlp_sha)
    assert arrays['features'].shape == (256, 15, 724) and arrays['labels'].tolist() == [1]*256
    assert len(set(seen)) == 256 and seen == arrays['cuts'].tolist() and seen[0] == 12000 and seen[-1] < 3006464
    assert details['models']['energy']['pooled']['confusion'][1][0] == 3840
    assert len(details['models']['mlp']['chronological_blocks']) == 10 and details['controls']['train_prior']['class'] == 2
    with pytest.raises(ValueError, match='SHA'): pilot.load_frozen_model(energy, '0'*64, 'energy')
    qualification['wave_sha256'] = 'd'*64; qualpath.write_text(json.dumps(qualification))
    with pytest.raises(ValueError, match='WAV SHA'):
        pilot.selection(wave, verification, 'b'*64, qualpath, pilot.sha(qualpath.read_bytes()), 'unused', energy, energy_sha, mlp, mlp_sha)


def test_selection_cli_failure_and_exclusive_output(tmp_path, monkeypatch, capsys):
    assert pilot.main([]) == 0 and 'dry_run' in capsys.readouterr().out
    monkeypatch.setattr(pilot, 'selection', lambda *a: (_ for _ in ()).throw(ValueError('synthetic failure')))
    output = tmp_path / 'report.json'; npz = tmp_path / 'out.npz'
    args = ['--stage', 'selection', '--wave', 'wave', '--verification-report', 'verify', '--verification-sha256', 'a'*64,
            '--qualification-report', 'qual', '--qualification-sha256', 'b'*64, '--metadata-dir', 'metadata',
            '--energy-report', 'energy', '--energy-sha256', 'c'*64, '--mlp-report', 'mlp', '--mlp-sha256', 'd'*64,
            '--output-json', str(output), '--output-npz', str(npz)]
    assert pilot.main(args) == 1 and not npz.exists()
    saved = json.loads(output.read_text()); assert not saved['complete'] and not saved['model_training'] and 'synthetic failure' in saved['terminal_error']
    before = output.read_bytes(); assert pilot.main(args) == 1 and output.read_bytes() == before


@pytest.mark.parametrize("hidden", [False, True])
def test_gradients_against_finite_differences(hidden):
    rng = np.random.default_rng(9)
    x = rng.normal(size=(7, 4))
    y = np.array([0, 1, 2, 0, 1, 0, 2])
    weights = len(y) / (3 * np.bincount(y))
    params = [rng.normal(size=(4, 3)), rng.normal(size=3)]
    if hidden:
        params = [rng.normal(size=(4, 5)), rng.normal(size=5), rng.normal(size=(5, 3)), rng.normal(size=3)]
    _, grads, _ = pilot.loss_gradient(x, y, weights, params)
    for parameter, gradient in zip(params, grads):
        for index in np.ndindex(parameter.shape):
            before = parameter[index]
            parameter[index] = before + 1e-6
            plus = pilot.loss_gradient(x, y, weights, params)[0]
            parameter[index] = before - 1e-6
            minus = pilot.loss_gradient(x, y, weights, params)[0]
            parameter[index] = before
            np.testing.assert_allclose(gradient[index], (plus - minus) / 2e-6, atol=2e-7, rtol=2e-5)


@pytest.mark.parametrize("method", ["energy", "mlp"])
def test_fit_deterministic_shared_normalizer_and_cost(method):
    rng = np.random.default_rng(4)
    labels = np.tile(np.arange(3, dtype=np.uint8), 8)
    features = rng.normal(0, 0.1, (24, 2, 724)).astype(np.float32)
    features[:, :, :3] += np.eye(3)[labels, None, :].astype(np.float32)
    arrays, report = pilot.fit(features, labels, method)
    again, repeat = pilot.fit(features, labels, method)
    assert report == repeat and report["loss_trace"][-1] < report["loss_trace"][0]
    assert len(report["loss_trace"]) == 33
    assert report["parameters"] == (15 if method == "energy" else 23299)
    assert report["classifier_macs"] == (12 if method == "energy" else 23264)
    np.testing.assert_array_equal(arrays["predictions"], again["predictions"])
    np.testing.assert_allclose(arrays["mean"], features.reshape(-1, 724).mean(axis=0), atol=1e-7)
    np.testing.assert_allclose(arrays["std"], features.reshape(-1, 724).std(axis=0), atol=1e-7)


def test_metrics_controls_and_failures():
    result = pilot.metrics(np.array([0, 0, 1, 2]), np.array([0, 1, 1, 1]))
    assert result["confusion"] == [[1, 1, 0], [0, 1, 0], [0, 1, 0]]
    np.testing.assert_allclose(result["per_class_f1"], [2 / 3, 1 / 2, 0])
    x = np.zeros((3, 2, 724), dtype=np.float32)
    with pytest.raises(ValueError):
        pilot.fit(x, np.array([0, 0, 1]), "energy")
    x[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        pilot.fit(x, np.array([0, 1, 2]), "energy")
    with pytest.raises(ValueError):
        pilot.fit(np.zeros((3, 2, 4)), np.array([0, 1, 2]), "energy")
    for labels in (np.array([0., 1.5, 2.]), np.array([0., np.nan, 2.]), np.array([0., 1., 2.])):
        with pytest.raises(ValueError):
            pilot.fit(np.zeros((3, 2, 724)), labels, "energy")
    for shape, labels in (((0, 2, 724), np.array([], dtype=int)), ((3, 0, 724), np.arange(3))):
        with pytest.raises(ValueError):
            pilot.fit(np.zeros(shape), labels, "energy")
    _, result = pilot.fit(np.zeros((3, 2, 724)), np.array([0, 1, 2]), "energy")
    assert result["controls"]["train_prior"]["class"] == 0
    assert result["controls"]["0"]["confusion"] == [[2, 0, 0], [2, 0, 0], [2, 0, 0]]


def test_prepared_integrity_and_shape(tmp_path):
    ids, cuts = pilot.cohort()
    path = tmp_path / "features.npz"
    np.savez_compressed(path, features=np.zeros((256, 15, 724), dtype=np.float32),
                        labels=np.arange(256, dtype=np.uint8) % 3, endpoint_indices=ids, cuts=cuts)
    raw = path.read_bytes()
    report = {"schema": pilot.SCHEMA, "stage": "prepare", "complete": True,
              "source_recording": pilot.RECORDING, "provenance": pilot.provenance(),
              "npz_artifact": {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "size_bytes": len(raw)}}
    report_path = tmp_path / "prepare.json"
    report_path.write_text(json.dumps(report))
    pin = hashlib.sha256(report_path.read_bytes()).hexdigest()
    assert pilot.load_prepared(path, report_path, pin)["features"].shape == (256, 15, 724)
    original = report["provenance"]["pilot_sha256"]
    report["provenance"]["pilot_sha256"] = "0" * 64
    report_path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="identity"):
        pilot.load_prepared(path, report_path, hashlib.sha256(report_path.read_bytes()).hexdigest())
    report["provenance"]["pilot_sha256"] = original
    report_path.write_text(json.dumps(report))
    pin = hashlib.sha256(report_path.read_bytes()).hexdigest()
    path.write_bytes(raw + b"bad")
    with pytest.raises(ValueError, match="SHA-256"):
        pilot.load_prepared(path, report_path, pin)
    report_path.write_text(report_path.read_text() + " ")
    with pytest.raises(ValueError, match="SHA-256"):
        pilot.load_prepared(path, report_path, pin)
    np.savez_compressed(path, features=np.zeros((256, 14, 724), dtype=np.float32),
                        labels=np.arange(256, dtype=np.uint8) % 3, endpoint_indices=ids, cuts=cuts)
    raw = path.read_bytes()
    report["npz_artifact"].update(sha256=hashlib.sha256(raw).hexdigest(), size_bytes=len(raw))
    report_path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="prepared arrays"):
        pilot.load_prepared(path, report_path, hashlib.sha256(report_path.read_bytes()).hexdigest())
    ids_float = ids.astype(float)
    np.savez_compressed(path, features=np.zeros((256, 15, 724), dtype=np.float32),
                        labels=np.arange(256, dtype=np.uint8) % 3, endpoint_indices=ids_float, cuts=cuts)
    raw = path.read_bytes()
    report["npz_artifact"].update(sha256=hashlib.sha256(raw).hexdigest(), size_bytes=len(raw))
    report_path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="prepared arrays"):
        pilot.load_prepared(path, report_path, hashlib.sha256(report_path.read_bytes()).hexdigest())
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for index in range(4):
            archive.writestr(f"{index}.npy", b"0" * (4 * 1024 * 1024))
    raw = buffer.getvalue()
    path.write_bytes(raw)
    report["npz_artifact"].update(sha256=hashlib.sha256(raw).hexdigest(), size_bytes=len(raw))
    report_path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="expanded"):
        pilot.load_prepared(path, report_path, hashlib.sha256(report_path.read_bytes()).hexdigest())


def test_cli_dry_run_failure_and_existing_outputs(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(pilot, "prepare", lambda *args: pytest.fail("dry run opened source"))
    assert pilot.main([]) == 0
    assert json.loads(capsys.readouterr().out)["source_opened"] is False
    report, npz = tmp_path / "result.json", tmp_path / "result.npz"
    args = ["--stage", "energy", "--prepared-npz", "missing.npz", "--prepare-report", "missing.json",
            "--prepare-report-sha256", "0" * 64, "--output-npz", str(npz), "--output-json", str(report)]
    assert pilot.main(args) == 1
    result = json.loads(report.read_text())
    assert not result["complete"] and result["terminal_error"] and not npz.exists()
    assert not result["model_training"] and not result["eval_data_opened"] and result["argv"]
    old = report.read_bytes()
    monkeypatch.setattr(pilot, "load_prepared", lambda *args: pytest.fail("existing output opened source"))
    assert pilot.main(args) == 1 and report.read_bytes() == old


def test_cli_prepare_then_fit_binds_artifacts(tmp_path, monkeypatch):
    ids, cuts = pilot.cohort()
    x = np.zeros((256, 15, 724), dtype=np.float32)
    y = np.arange(256, dtype=np.uint8) % 3
    x[:, :, :3] = np.eye(3, dtype=np.float32)[y, None, :]
    monkeypatch.setattr(pilot, "prepare", lambda *args: ({"features": x, "labels": y, "endpoint_indices": ids, "cuts": cuts}, {"wave_sha256": "0" * 64}))
    prep_npz, prep_json = tmp_path / "prep.npz", tmp_path / "prep.json"
    assert pilot.main(["--stage", "prepare", "--wave", "unused", "--verification-report", "unused",
                       "--verification-sha256", "0" * 64, "--output-npz", str(prep_npz), "--output-json", str(prep_json)]) == 0
    prep = json.loads(prep_json.read_text())
    assert prep["complete"] and not prep["model_training"] and not prep["eval_data_opened"]
    assert prep["provenance_unchanged"] and prep["provenance"] == prep["provenance_after"]
    fit_npz, fit_json = tmp_path / "fit.npz", tmp_path / "fit.json"
    assert pilot.main(["--stage", "energy", "--prepared-npz", str(prep_npz), "--prepare-report", str(prep_json),
                       "--prepare-report-sha256", hashlib.sha256(prep_json.read_bytes()).hexdigest(),
                       "--output-npz", str(fit_npz), "--output-json", str(fit_json)]) == 0
    result = json.loads(fit_json.read_text())
    assert result["complete"] and result["model_training"] and not result["eval_data_opened"]
    assert result["unique_time_cuts"] == 256 and result["channel_examples"] == 3840
    assert result["shared_weights"] and result["shared_normalizer"] and result["provenance_unchanged"]
    for report, artifact in ((prep, prep_npz), (result, fit_npz)):
        raw = artifact.read_bytes()
        assert report["npz_artifact"] == {"path": str(artifact), "size_bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def test_cli_rejects_provenance_mutation(tmp_path, monkeypatch):
    snapshots = iter([{"head": "before"}, {"head": "after"}])
    monkeypatch.setattr(pilot.qualifier, "provenance", lambda: next(snapshots))
    monkeypatch.setattr(pilot, "prepare", lambda *args: ({"x": np.zeros(1)}, {}))
    report, npz = tmp_path / "report.json", tmp_path / "out.npz"
    assert pilot.main(["--stage", "prepare", "--wave", "unused", "--verification-report", "unused",
                       "--verification-sha256", "0" * 64, "--output-npz", str(npz), "--output-json", str(report)]) == 1
    result = json.loads(report.read_text())
    assert not result["complete"] and "provenance changed" in result["terminal_error"]
    assert not result["provenance_unchanged"] and not npz.exists()
