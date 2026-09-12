"""Finitehop pilot entry and frozen design checks without source execution."""
import importlib.util
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _runner(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / 'scripts/data'))
    spec = importlib.util.spec_from_file_location('finitehop_runner', ROOT / 'scripts/data/run_indoor_spatial_finitehop.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('args', [[], ['--matched-controls']])
def test_readiness_does_not_open_source_or_parents(monkeypatch, capsys, args):
    runner = _runner(monkeypatch)
    def forbidden(*args, **kwargs):
        raise AssertionError('readiness must be read-only and sourcefree')
    monkeypatch.setattr(runner, '_load_bound_result', forbidden)
    monkeypatch.setattr(runner, '_exclusive_json', forbidden)
    assert runner.main(args) == 0
    assert '"opens_source": false' in capsys.readouterr().out


def test_single_thread_guard_precedes_source(monkeypatch):
    runner = _runner(monkeypatch)
    monkeypatch.setenv('OMP_NUM_THREADS', '2')
    with pytest.raises(ValueError, match='single numerical threads'):
        runner.main(['--allow-source-check'])


def test_pilot_has_fixed_horizons_cost_and_parent_snapshots(monkeypatch):
    runner = _runner(monkeypatch)
    config, base, snapshots = runner.load_config()
    assert config['horizons'] == [0, 1, 2, 'global']
    assert config['maximum_projection_seconds'] == 180
    assert config['requested_steps'] == 865
    assert config['sourcefree_steps'] == 105
    assert len(snapshots) == 4
    assert base['compact_parent_result_sha256'] == 'bf011cf2ab26b2df561a4441c69d30b1b3a31f0cb6bac70cf670ce99c3790c09'


def test_matched_config_keeps_window_graph_budget_and_frozen_parent(monkeypatch):
    runner = _runner(monkeypatch)
    old, _, _ = runner.load_config()
    new, _, snapshots = runner.load_config(True)
    for key in ('base_config', 'horizons', 'roster_seeds', 'requested_steps', 'sourcefree_steps',
                'maximum_projection_seconds', 'geometry', 'information', 'statistics'):
        assert new[key] == old[key]
    assert new['origin_control_seed'] == 2026091201
    assert new['matched_parent_result_sha256'] == 'dd6c62bb22422e44fdc1741053b785644aa4820217cdc2618839431d61484e2e'
    assert runner.MATCHED_CONFIG in snapshots
