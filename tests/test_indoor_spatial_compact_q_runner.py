"""Readiness must not load native campaigns or write experimental output."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _runner(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / 'scripts/data'))
    spec = importlib.util.spec_from_file_location('compact_q_runner', ROOT / 'scripts/data/run_indoor_spatial_compact_q.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_readiness_has_no_source_or_output(monkeypatch, capsys):
    runner = _runner(monkeypatch)
    import autorole.data.indoor_spatial_patterns_loader as loader
    def forbidden(*args, **kwargs):
        raise AssertionError('readiness must not open source or output')
    monkeypatch.setattr(loader, 'load_development_campaign', forbidden)
    monkeypatch.setattr(runner, '_exclusive_json', forbidden)
    monkeypatch.setattr(runner, '_load_bound_result', forbidden)
    assert runner.main([]) == 0
    assert '"opens_source": false' in capsys.readouterr().out


def test_config_rank_and_parent_are_fixed(monkeypatch):
    runner = _runner(monkeypatch)
    from autorole.data.indoor_spatial_received_temporal_experiment import require_design
    config, snapshots = runner.load_config()
    assert config['compact_rank'] == 3
    assert len(snapshots) == 3
    assert config['compact_parent_result_sha256'] == 'bf011cf2ab26b2df561a4441c69d30b1b3a31f0cb6bac70cf670ce99c3790c09'
    with pytest.raises(ValueError):
        require_design({**config, 'compact_rank': 4})


def test_source_execution_requires_single_threads_before_source(monkeypatch):
    runner = _runner(monkeypatch)
    monkeypatch.setenv('OMP_NUM_THREADS', '2')
    with pytest.raises(ValueError, match='single numerical threads'):
        runner.main(['--allow-source-check'])
