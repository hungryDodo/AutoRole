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


@pytest.mark.parametrize('args', [[], ['--rank-belief'], ['--residual-belief'],
    ['--residual-belief', '--residual-config', 'configs/tasks/indoor_spatial_residual_belief_v2.yaml']])
def test_readiness_has_no_source_or_output(monkeypatch, capsys, args):
    runner = _runner(monkeypatch)
    import autorole.data.indoor_spatial_patterns_loader as loader
    def forbidden(*args, **kwargs):
        raise AssertionError('readiness must not open source or output')
    monkeypatch.setattr(loader, 'load_development_campaign', forbidden)
    monkeypatch.setattr(runner, '_exclusive_json', forbidden)
    monkeypatch.setattr(runner, '_load_bound_result', forbidden)
    assert runner.main(args) == 0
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


def test_rank_config_keeps_all_inherited_snapshots(monkeypatch):
    runner = _runner(monkeypatch)
    from autorole.data.indoor_spatial_received_temporal_experiment import require_design
    config, snapshots = runner.load_config(rank_belief=True)
    assert len(snapshots) == 4
    assert config['belief_rank'] == 9
    assert config['compact_rank'] == 3
    assert config['rank_parent_result_sha256'] == '82c7efae8aaf56f9583329c6df36d156c200cd3a0e50fa9f1474bf8d69346a21'
    require_design(config)
    with pytest.raises(ValueError):
        require_design({**config, 'belief_rank': 10})


def test_residual_config_keeps_five_snapshots_and_both_modes(monkeypatch):
    runner = _runner(monkeypatch)
    from autorole.data.indoor_spatial_received_temporal_experiment import require_design
    config, snapshots = runner.load_config(residual_belief=True)
    assert len(snapshots) == 5
    assert config['temporal_rank_belief'] is True
    assert config['belief_rank'] == 9
    assert config['residual_modes'] == ['diagonal', 'node_block']
    require_design(config)
    with pytest.raises(ValueError):
        require_design({**config, 'residual_modes': ['diagonal']})


def test_versioned_residual_retry_preserves_protocol(monkeypatch):
    runner = _runner(monkeypatch)
    old, _ = runner.load_config(residual_belief=True)
    new, snapshots = runner.load_config(residual_belief=True,
        residual_config='configs/tasks/indoor_spatial_residual_belief_v2.yaml')
    assert {k for k in old if old[k] != new[k]} == {'id', 'output_json'}
    assert len(snapshots) == 5
    assert ROOT / 'configs/tasks/indoor_spatial_residual_belief_v2.yaml' in snapshots
    with pytest.raises(ValueError, match='requires residual belief'):
        runner.load_config(residual_config='configs/tasks/indoor_spatial_residual_belief_v2.yaml')
    with pytest.raises(ValueError, match='under configs/tasks'):
        runner.load_config(residual_belief=True, residual_config='/tmp/untrusted.yaml')
