import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('locata_selector_stability', ROOT / 'scripts/data/check_locata_selector_stability.py')
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def fixture():
    labels = (np.arange(256) % 3).astype(np.uint8)
    p = np.full((256, 15, 3), .1, dtype=np.float32)
    p[np.arange(256)[:, None], np.arange(15)[None, :], labels[:, None]] = .8
    return p, labels


def models():
    linear = {'mean': np.zeros(4), 'std': np.ones(4), 'parameter_0': np.zeros((4, 3)), 'parameter_1': np.zeros(3)}
    wide = {'mean': np.zeros(4), 'std': np.ones(4), 'parameter_0': np.zeros((4, 28)), 'parameter_1': np.zeros(28),
            'parameter_2': np.zeros((28, 3)), 'parameter_3': np.zeros(3)}
    moment = dict(wide, mean=np.zeros(10), std=np.ones(10), parameter_0=np.zeros((10, 16)), parameter_1=np.zeros(16), parameter_2=np.zeros((16, 3)))
    return {'linear': linear, 'mean_mlp': wide, 'moment_mlp': moment}


def test_blocks_rank_ties_and_missing_class_guard():
    p, labels = fixture()
    assert [block.tolist()[:2] + block.tolist()[-2:] for block in runner.blocks()] == [[0, 1, 62, 63], [64, 65, 126, 127], [128, 129, 190, 191], [192, 193, 254, 255]]
    ranking = runner.ranked_rawmean(p, labels, 2, np.arange(256))
    assert len(ranking) == 105 and ranking[0][0] == (0, 1)
    bad = labels.copy(); bad[:] = 0
    with pytest.raises(ValueError, match='missing class'):
        runner.ranked_rawmean(p, bad, 1, np.arange(256))
    complement_missing = labels.copy(); complement_missing[64:] = np.where(np.arange(192) % 2, 1, 2)
    with pytest.raises(ValueError, match='missing class'):
        runner.ranked_rawmean(p, complement_missing, 1, np.arange(64, 256))


def test_omitted_label_poison_only_leaves_its_complement_unchanged():
    p, labels = fixture()
    base, rows, _ = runner.analyze(p, labels, models())
    poisoned = labels.copy(); poisoned[:64] = (poisoned[:64] + 1) % 3
    altered, changed_rows, _ = runner.analyze(p, poisoned, models())
    keep = [row for row in rows if row[1] == 'omit_block_0']
    changed_keep = [row for row in changed_rows if row[1] == 'omit_block_0']
    assert keep == changed_keep


def test_all_methods_rows_and_predictions_are_bounded(monkeypatch):
    p, labels = fixture()
    summaries, rows, saved = runner.analyze(p, labels, models())
    assert len(rows) == 29700 and len(saved) == 60
    assert summaries['raw_mean']['4']['full_winner'] == [0, 1, 2, 3]
    assert all(value.shape in ((256,), (192,)) and value.dtype == np.uint8 for value in saved.values())


def test_dry_run_and_actual_r1_only_contract(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(runner.fusion, 'load_features', lambda *args: pytest.fail('dry run read input'))
    monkeypatch.setattr(runner.learned, 'load_oof', lambda *args: pytest.fail('dry run read folds'))
    assert runner.main([]) == 0
    assert json.loads(capsys.readouterr().out) == {'mode': 'dry_run', 'source_read': False, 'writes_output': False, 'expected_rows': 29700}
    p, labels = fixture(); data = {'labels': labels, 'cuts': np.arange(256, dtype=np.int64)}
    monkeypatch.setattr(runner.pilot.qualifier, '_output_path', lambda value: str(value))
    monkeypatch.setattr(runner.source, '_resources', lambda *args: {'accepted': True})
    monkeypatch.setattr(runner.pilot, 'provenance', lambda: {'head': 'synthetic'})
    monkeypatch.setattr(runner.learned, 'load_mean', lambda *args: pytest.fail('R2 loader accessed'))
    monkeypatch.setattr(runner.fusion, 'load_features', lambda *args: (data, {'report': 'r1', 'report_sha256': runner.pilot.PREPARE_SHA}))
    monkeypatch.setattr(runner.learned, 'load_oof', lambda *args: (p, []))
    monkeypatch.setattr(runner, '_load_models', lambda *args: (models(), {'synthetic': True}))
    monkeypatch.setattr(runner, 'analyze', lambda *args: ({}, [], {'only': np.zeros(1, dtype=np.uint8)}))
    folds = sum((['--fold-report', str(i), '--fold-sha256', sha] for i, sha in enumerate(runner.learned.FOLD_SHA)), [])
    base = ['--actual', '--r1-report', 'r1', *folds,
            '--linear-fit-report', 'linear', '--linear-fit-sha256', 'a'*64,
            '--mean-mlp-fit-report', 'mean', '--mean-mlp-fit-sha256', 'b'*64,
            '--moment-mlp-fit-report', 'moment', '--moment-mlp-fit-sha256', 'c'*64]
    report, arrays, table = tmp_path/'report.json', tmp_path/'result.npz', tmp_path/'rows.csv'
    assert runner.main(base + ['--output-json', str(report), '--output-npz', str(arrays), '--output-csv', str(table)]) == 0
    result = json.loads(report.read_text())
    assert result['complete'] and result['csv_rows'] == 0 and not result['recording2_opened'] and not result['recording3_opened'] and not result['model_training']
    assert result['model_bindings'] == {'synthetic': True}
    for name in ('learned', 'convergence', 'fusion'):
        assert result[f'{name}_sha256_before'] == result[f'{name}_sha256_after']
    with pytest.raises(FileExistsError):
        runner.main(base + ['--output-json', str(report), '--output-npz', str(arrays), '--output-csv', str(table)])


def test_actual_retains_provenance_failure(tmp_path, monkeypatch):
    p, labels = fixture(); data = {'labels': labels, 'cuts': np.arange(256, dtype=np.int64)}
    monkeypatch.setattr(runner.pilot.qualifier, '_output_path', lambda value: str(value))
    monkeypatch.setattr(runner.source, '_resources', lambda *args: {})
    versions = iter(({'head': 'before'}, {'head': 'after'})); monkeypatch.setattr(runner.pilot, 'provenance', lambda: next(versions))
    monkeypatch.setattr(runner.fusion, 'load_features', lambda *args: (data, {}))
    monkeypatch.setattr(runner.learned, 'load_oof', lambda *args: (p, []))
    monkeypatch.setattr(runner, '_load_models', lambda *args: (models(), {}))
    monkeypatch.setattr(runner, 'analyze', lambda *args: ({}, [], {'only': np.zeros(1, dtype=np.uint8)}))
    folds = sum((['--fold-report', str(i), '--fold-sha256', sha] for i, sha in enumerate(runner.learned.FOLD_SHA)), [])
    base = ['--actual', '--r1-report', 'r1', *folds,
            '--linear-fit-report', 'linear', '--linear-fit-sha256', 'a'*64,
            '--mean-mlp-fit-report', 'mean', '--mean-mlp-fit-sha256', 'b'*64,
            '--moment-mlp-fit-report', 'moment', '--moment-mlp-fit-sha256', 'c'*64]
    report = tmp_path/'failure.json'
    assert runner.main(base + ['--output-json', str(report), '--output-npz', str(tmp_path/'result.npz'), '--output-csv', str(tmp_path/'rows.csv')]) == 1
    retained = json.loads(report.read_text())
    assert not retained['complete'] and 'provenance changed' in retained['terminal_error']


def test_load_models_validates_parent_normalization_and_records_bindings(monkeypatch):
    calls = []
    args = SimpleNamespace(**{f'{head}_fit_report': f'{head}.json' for head in ('linear', 'mean_mlp', 'moment_mlp')},
                           **{f'{head}_fit_sha256': str(i) * 64 for i, head in enumerate(('linear', 'mean_mlp', 'moment_mlp'), 1)})
    def parent(path, sha, head, folds):
        dim = 10 if head == 'moment_mlp' else 4
        return {'mean': np.zeros(dim), 'std': np.ones(dim)}, {'report': path, 'sha256': sha, 'npz': {'path': path+'.npz', 'sha256': sha, 'size_bytes': 1}}
    def successor(path, sha, folds, head):
        calls.append((path, sha, head)); dim = 10 if head == 'moment_mlp' else 4
        return {'mean': np.zeros(dim), 'std': np.ones(dim)}
    monkeypatch.setattr(runner.learned, 'load_head', parent); monkeypatch.setattr(runner.convergence, 'load_successor', successor)
    monkeypatch.setattr(runner.pilot, '_read_pinned', lambda path, sha, cap: json.dumps({'npz_artifact': {'path': path+'.npz', 'sha256': sha, 'size_bytes': 1}}).encode())
    loaded, bindings = runner._load_models(args, [])
    assert set(loaded) == {'linear', 'mean_mlp', 'moment_mlp'} and [call[2] for call in calls] == ['linear', 'mean_mlp', 'moment_mlp']
    assert all(value['kind'] == 'frozen_successor_head' and 'parent' in value for value in bindings.values())
    def mismatched(*args):
        return {'mean': np.ones(4), 'std': np.ones(4)}
    monkeypatch.setattr(runner.convergence, 'load_successor', mismatched)
    with pytest.raises(ValueError, match='normalization'):
        runner._load_models(args, [])
