import importlib.util
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / 'scripts/data'))
    spec = importlib.util.spec_from_file_location('timing_runner', ROOT / 'scripts/data/run_indoor_local_timing.py')
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def test_periodic_counts_cyclic_gaps_and_prefix_are_matched(monkeypatch):
    m = runner(monkeypatch)
    cfg, pc, _, _ = m.load_config()
    for seed in pc['roster_seeds']:
        schedules = m.schedules(859, seed, pc, cfg)
        for name, a in schedules.items():
            assert a[0].all()
            np.testing.assert_array_equal(a[1:].reshape(33, 26, 13).sum(1), 6)
            np.testing.assert_array_equal(a[:105], m.schedules(105, seed, pc, cfg)[name])
        assert schedules['periodic_staggered'][1:].sum(1).max() == 3
        assert schedules['periodic_synchronous'][1:].sum(1).max() == 13
        for name in ('periodic_synchronous', 'periodic_staggered'):
            for n in range(13):
                times = np.flatnonzero(schedules[name][1:27, n])
                assert sorted(np.diff(np.r_[times, times[0] + 26])) == [4, 4, 4, 4, 5, 5]


def test_readiness_is_sourcefree(monkeypatch, capsys):
    m = runner(monkeypatch)
    import autorole.data.indoor_spatial_patterns_loader as loader
    monkeypatch.setattr(loader, 'load_development_campaign', lambda *_: pytest.fail('native opened'))
    assert m.main([]) == 0
    assert '"opens_source": false' in capsys.readouterr().out


def test_single_schedule_arrays_preserve_pilot_results(monkeypatch):
    import io
    from autorole.data.indoor_spatial_finitehop import geometry_connected_radius
    m = runner(monkeypatch)
    cfg, pc, _, _ = m.load_config()
    values = np.random.default_rng(17).normal(size=(27, 13, 2))
    mesh, _ = geometry_connected_radius(np.eye(13))
    actions = m.schedules(27, pc['roster_seeds'][0], pc, cfg)['periodic_staggered']
    # Deterministic fake decoder exercises both history paths without fitted weights.
    monkeypatch.setattr(m, '_rollout', lambda model, histories, channels:
                        m._hold_predictions(histories, channels)[0] + model)
    models = {'direct_h30_peer_seed1': .1, 'direct_h30_nopeer_seed1': .2}
    legacy = m.evaluate_schedule(values, actions, mesh, models, cfg)
    compact = m.evaluate_schedule(values, actions, mesh, models, cfg, retain_arrays=True)
    assert legacy['costs'] == compact['costs']
    np.testing.assert_array_equal(legacy['sensing_actions'], compact['sensing_actions'])
    arrays = {}
    for name, row in compact['variants'].items():
        assert isinstance(row['perstep_squared_errors'], np.ndarray)
        arrays[name] = row['perstep_squared_errors']
        for key, value in row.items():
            if key != 'perstep_counts':
                np.testing.assert_array_equal(value, legacy['variants'][name][key])
        assert row['perstep_counts'] == legacy['variants'][name]['perstep_counts']
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    buffer.seek(0)
    with np.load(buffer, allow_pickle=False) as restored:
        assert set(restored.files) == set(arrays)
        for key, value in arrays.items():
            np.testing.assert_array_equal(restored[key], value)
            assert restored[key].dtype == value.dtype


def test_cost_refusal_and_projection_include_both_native_phases(monkeypatch, tmp_path):
    import json
    m = runner(monkeypatch)
    cfg, _, _, _ = m.load_config()
    assert m.projected_seconds(2., cfg) == pytest.approx(1.25 * 2 * 2 * 859 / 105)
    import autorole.data.indoor_spatial_patterns_loader as loader
    monkeypatch.setattr(loader, 'load_development_campaign', lambda *_: pytest.fail('native opened'))
    monkeypatch.setattr(m, '_inside_output', lambda _: tmp_path / 'refusal.json')
    monkeypatch.setattr(m, 'projected_seconds', lambda *_: 601.)
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        monkeypatch.setenv(key, '1')
    assert m.main(['--allow-source-check']) == 0
    result = json.loads((tmp_path / 'refusal.json').read_text())['result']
    assert result['status'] == 'SOURCEFREE_COST_EXCEEDED'
    assert not result['rosters'] and not result['training_executed']
